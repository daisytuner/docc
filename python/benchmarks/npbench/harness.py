import argparse
import inspect
import os
import re
import sys
import time
import numpy as np
import pytest
import docc.python
from docc.benchmarks.perf import PerfControl
from docc.benchmarks import reset_instrumentation


_GLOBAL_CAPSYS = None


def _get_func_param_names(func):
    """Get the parameter names of a function, excluding **kwargs."""
    sig = inspect.signature(func)
    return [
        name
        for name, param in sig.parameters.items()
        if param.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    ]


def _filter_params_for_func(func, all_params):
    """Filter params dict to only include parameters the function accepts."""
    param_names = _get_func_param_names(func)
    return {k: v for k, v in all_params.items() if k in param_names}


def _build_kernel_args(kernel_func, all_params):
    """Build the argument list for kernel_func in the correct order."""
    param_names = _get_func_param_names(kernel_func)
    return [all_params[name] for name in param_names]


def _combine_params_with_init_returns(params, initialize_func, init_returns):
    """
    Combine original parameters with initialize function return values.

    Uses the initialize function's return annotation or infers names from
    the kernel function parameters that aren't in the original params.
    """
    # Start with a copy of original params
    combined = dict(params)

    # Get return annotation if available
    sig = inspect.signature(initialize_func)
    if sig.return_annotation != inspect.Signature.empty:
        # If there's a return annotation, try to use it
        # This would require the function to have typed returns like -> Tuple[...]
        pass

    # For now, we need to infer the names from the source or use a naming convention
    # We'll get the names from the initialize function's source if possible
    try:
        source = inspect.getsource(initialize_func)
        # Look for a return statement and extract variable names
        import re

        # Match "return var1, var2, ..." pattern
        match = re.search(
            r"return\s+([a-zA-Z_][a-zA-Z0-9_]*(?:\s*,\s*[a-zA-Z_][a-zA-Z0-9_]*)*)\s*$",
            source,
            re.MULTILINE,
        )
        if match:
            return_names = [name.strip() for name in match.group(1).split(",")]
            if not isinstance(init_returns, tuple):
                init_returns = (init_returns,)
            if len(return_names) == len(init_returns):
                for name, value in zip(return_names, init_returns):
                    combined[name] = value
                return combined
    except (OSError, TypeError):
        pass

    # Fallback: if we can't extract names, just return init_returns as a tuple
    # and the caller should handle it differently
    return combined, init_returns


def _to_host(obj):
    """Recursively bring cupy arrays back to host (numpy) for verification.

    Only called on the device-resident path, where cupy is guaranteed to be
    importable (the artifact ran on the device).
    """
    import cupy as cp

    if isinstance(obj, cp.ndarray):
        return cp.asnumpy(obj)
    if isinstance(obj, tuple):
        return tuple(_to_host(o) for o in obj)
    if isinstance(obj, list):
        return [_to_host(o) for o in obj]
    return obj


class SDFGVerification:
    def __init__(
        self,
        verification: dict,
        non_critical: bool = False,
        capsys=None,
        atol=1e-5,
        rtol=1e-8,
        device_resident=None,
    ):
        self._verification = verification
        self._non_critical = non_critical
        self._capsys = capsys
        self.atol = atol
        self.rtol = rtol
        # Expected device-residency promotion result (True/False), or None to
        # skip the check.
        self._device_resident = device_resident

    def verify(
        self, stats: dict, test_file: str, test_target: str, device_resident=None
    ) -> None:
        print(stats)
        all_good = True
        for key, val in self._verification.items():
            if not self._non_critical:
                if key not in stats:
                    assert val == 0, f"Key {key} not found in stats"
                else:
                    assert (
                        stats[key] == val
                    ), f"Key {key} has value {stats[key]} but expected {val}"
            else:
                if key in stats:
                    stat = stats[key]
                else:
                    stat = None

                if stat is None or stat != val:
                    capsys = self._capsys or _GLOBAL_CAPSYS
                    if capsys is None:
                        raise RuntimeError(
                            "Non-critical verification requires pytest's capsys fixture"
                        )
                    with capsys.disabled():
                        if all_good:
                            print()
                        print(
                            f"::error file=python/{test_file},title={test_target}::Report key {key} is {stat}, expected {val}",
                        )
                    all_good = False

        # Optional device-residency expectation.
        if self._device_resident is not None:
            if not self._non_critical:
                assert device_resident == self._device_resident, (
                    f"Expected device_resident={self._device_resident} "
                    f"but got {device_resident}"
                )
            elif device_resident != self._device_resident:
                capsys = self._capsys or _GLOBAL_CAPSYS
                if capsys is None:
                    raise RuntimeError(
                        "Non-critical verification requires pytest's capsys fixture"
                    )
                with capsys.disabled():
                    if all_good:
                        print()
                    print(
                        f"::error file=python/{test_file},title={test_target}::"
                        f"Device residency is {device_resident}, expected {self._device_resident}",
                    )
                all_good = False

        if all_good:
            print("All verifications passed.")


def run_benchmark(initialize_func, kernel_func, parameters, name, args=None):
    if args is None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--size", type=str, default="paper")
        parser.add_argument("--docc", action="store_true")
        parser.add_argument("--numpy", action="store_true")
        parser.add_argument("--target", type=str, default="none")
        parser.add_argument("--n_runs", type=int, default=10)
        parser.add_argument("--remote-tuning", action="store_true", default=False)
        args = parser.parse_args()

    if args.size not in parameters:
        print(f"Unknown size: {args.size}. Available sizes: {list(parameters.keys())}")
        return

    params = parameters[args.size]

    # Filter params to only include what initialize_func needs
    init_params = _filter_params_for_func(initialize_func, params)
    init_returns = initialize_func(**init_params)

    # Combine original params with initialize return values
    combined = _combine_params_with_init_returns(params, initialize_func, init_returns)
    if isinstance(combined, tuple):
        # Fallback case - couldn't extract return names
        combined, init_returns = combined
        print("Warning: Could not extract return names from initialize function")

    # Build kernel arguments in the correct order
    kernel_args = _build_kernel_args(kernel_func, combined)

    # Gates perf-stat counters to the timed region when launched under
    # `perf stat --control` (no-op otherwise). Shared by the numpy and docc paths.
    perf = PerfControl.from_env()

    if args.numpy:
        # Create a copy of inputs for numpy execution to avoid modification
        inputs_ref = [x.copy() if isinstance(x, np.ndarray) else x for x in kernel_args]

        # Warmup: absorb one-time costs (imports, first-call caches) outside the
        # measured region.
        kernel_func(*inputs_ref)

        with perf.measure():
            for _ in range(args.n_runs):
                start = time.time()
                # Execute the original python function (undecorated)
                kernel_func(*inputs_ref)
                end = time.time()
                print(f"Numpy execution time: {end - start:.6f} seconds")

    if args.docc:
        # Create a copy of inputs for docc execution
        inputs_docc = [
            x.copy() if isinstance(x, np.ndarray) else x for x in kernel_args
        ]
        # Execute the decorated function
        kernel_with_target = docc.python.native(
            kernel_func,
            target=args.target,
            remote_tuning=args.remote_tuning,
            symbolic_shapes=False,
        )

        # Compile with host arrays (shape inference / caching), then feed
        # device-resident artifacts with cupy arrays so the benchmark measures
        # pure on-device execution without host<->device copies at the boundary.
        compiled = kernel_with_target.compile(*inputs_docc)
        if compiled.device_resident:
            import cupy as cp

            device_inputs = [
                cp.asarray(x) if isinstance(x, np.ndarray) else x for x in inputs_docc
            ]

            def _run_docc():
                compiled(*device_inputs)
                cp.cuda.runtime.deviceSynchronize()

        else:

            def _run_docc():
                compiled(*inputs_docc)

        times = []

        # Warmup: the first invocation absorbs one-time cold-start costs (CUDA
        # context init, kernel module load). Run it untimed and outside the
        # perf-counted region so measurements reflect the steady-state runtime.
        _run_docc()

        # The RTL aggregates every region invocation, including the warmup above;
        # drop those so region counts/durations match only the measured runs.
        reset_instrumentation()

        with perf.measure():
            for _ in range(args.n_runs):
                start = time.time()
                _run_docc()
                end = time.time()
                times.append(end - start)
                print(f"Docc execution time (cached): {end - start:.6f} seconds")

        # print(f"Average Docc execution time over {N+1} runs: {np.mean(times):.6f} seconds")
        # print(f"Average Docc execution time (cached) over {N} runs: {np.mean(times[1:]):.6f} seconds")


# docc.sdfg_rpc_context = docc.DaisytunerTransfertuningRpcContext.from_docc_config()


def run_pytest(
    initialize_func,
    kernel_func,
    parameters,
    target="none",
    verifier: SDFGVerification | None = None,
    remote_tuning=False,
):
    if verifier is None:
        raise ValueError("run_pytest requires an SDFGVerification instance")

    if sys.platform == "darwin":
        if target == "cuda" or target == "rocm":
            return

    # Use the smallest size for testing
    size = "S"
    if "S" not in parameters:
        size = list(parameters.keys())[0]

    params = parameters[size]

    # Filter params to only include what initialize_func needs
    init_params = _filter_params_for_func(initialize_func, params)
    init_returns = initialize_func(**init_params)

    # Combine original params with initialize return values
    combined = _combine_params_with_init_returns(params, initialize_func, init_returns)
    if isinstance(combined, tuple):
        # Fallback case - couldn't extract return names
        combined, init_returns = combined
        raise ValueError(
            "Could not extract return names from initialize function. "
            "Ensure the return statement uses simple variable names."
        )

    # Build kernel arguments in the correct order
    kernel_args = _build_kernel_args(kernel_func, combined)

    # Run Python version
    inputs_ref = [x.copy() if isinstance(x, np.ndarray) else x for x in kernel_args]
    res_ref = kernel_func(*inputs_ref)

    # Run Docc version
    inputs_docc = [x.copy() if isinstance(x, np.ndarray) else x for x in kernel_args]

    kernel_with_target = docc.python.native(
        kernel_func,
        target=target,
        category="server",
        remote_tuning=remote_tuning,
        symbolic_shapes=True,
    )

    # Compile with host arrays so shape inference and caching are correct, then
    # learn whether the device-residency promotion pass succeeded.
    compiled = kernel_with_target.compile(*inputs_docc)
    device_resident = compiled.device_resident

    if device_resident:
        # Device-resident artifacts keep their data on the device: feed cupy
        # arrays (no host<->device copies at the boundary), then synchronize the
        # results and any in-place argument writes back to the host so the
        # numerical checks below run against numpy arrays.
        import cupy as cp

        device_inputs = [
            cp.asarray(x) if isinstance(x, np.ndarray) else x for x in inputs_docc
        ]
        res_docc = compiled(*device_inputs)
        cp.cuda.runtime.deviceSynchronize()
        res_docc = _to_host(res_docc)
        for i in range(len(inputs_docc)):
            if isinstance(inputs_docc[i], np.ndarray):
                inputs_docc[i] = cp.asnumpy(device_inputs[i])
    else:
        res_docc = compiled(*inputs_docc)

    sdfg = kernel_with_target.last_sdfg
    assert sdfg is not None
    stats = sdfg.loop_report()
    print(stats)  # {'FOR': 5, 'MAP': 2, 'CPU': 2, ...}
    assert stats is not None, "No stats found in SDFG."
    test_id = os.environ.get("PYTEST_CURRENT_TEST")
    if test_id:
        match = re.match(r"^([^:\[]+)::[^\[]+\[([^]]+)]", test_id)
        if match:
            test_case = match.group(1)
            test_sub = match.group(2)
        else:
            test_case = test_id
            test_sub = target
    else:
        test_case = f"unknown"

    # Validate return values if they exist
    if res_ref is not None:
        assert res_docc is not None
        if isinstance(res_ref, tuple):
            for i in range(len(res_ref)):
                np.testing.assert_allclose(
                    np.asarray(res_docc[i]),
                    np.asarray(res_ref[i]),
                    rtol=verifier.rtol,
                    atol=verifier.atol,
                )
        else:
            np.testing.assert_allclose(
                np.asarray(res_docc),
                np.asarray(res_ref),
                rtol=verifier.rtol,
                atol=verifier.atol,
            )

    # Validate arguments (in-place modifications)
    for i in range(len(kernel_args)):
        if isinstance(kernel_args[i], np.ndarray):
            np.testing.assert_allclose(
                np.asarray(inputs_docc[i]),
                np.asarray(inputs_ref[i]),
                rtol=verifier.rtol,
                atol=verifier.atol,
            )

    verifier.verify(stats, test_case, test_sub, device_resident=device_resident)

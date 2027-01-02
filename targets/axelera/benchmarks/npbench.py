"""Compatibility survey and individual Daisy benchmarks of upstream NPBench kernels."""

import argparse
import ast
import copy
import importlib
import inspect
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "python"
KERNELS = UPSTREAM / "benchmarks/npbench"
UNIT_ROUNDOFF = 2.0**-11
# The same composed softmax budget as the card tests' models/test_layers.py (../python/tests).
ROUNDING_BUDGETS = {"deep_learning/softmax": 5}
# Kernels of slices, additions, subtractions and products only, in the order the device evaluates them (Python's):
# running them on _Bound arguments propagates the error bounds through every step, time loops included.
EXECUTED_BUDGETS = {"polybench/jacobi_2d"}
# Kernels whose worst-case bounds compound over their time steps far past what the device loses, as stable schemes
# cancel errors the bounds add up: the device must match running them in float18 arithmetic (see _Float18), to within
# a rounding, and so lose no more than that emulation does.
EMULATED_BUDGETS = {"polybench/fdtd_2d"}
# Metis: three reconstruction roundings plus two 2.5-u scale reciprocals.
MATMUL_ROUNDINGS = 8
TIME_PARAMETERS = {"TSTEPS", "TMAX", "nt", "nit"}
SUCCESS = {"pass", "unvalidated"}


@dataclass
class _Bound:
    value: np.ndarray
    error: np.ndarray
    valid: bool = True

    def __post_init__(self):
        # Keep every modeled intermediate well inside float18's normal exponent range. Values cancellation leaves
        # below 2**-40, far above its smallest normal, change by less than that when the device rounds or flushes them.
        self.value = np.asarray(self.value, dtype=np.float64)
        self.error = np.asarray(self.error, dtype=np.float64)
        tiny = (self.value != 0) & (np.abs(self.value) < 2.0**-40)
        if np.any(tiny):
            self.error = self.error + np.where(tiny, 2.0**-40, 0.0)
        self.valid = bool(
            self.valid
            and np.all(np.isfinite(self.value))
            and np.all(np.isfinite(self.error))
            and np.all(np.abs(self.value) + self.error <= 2.0**40)
        )

    @classmethod
    def input(cls, value):
        value = np.asarray(value, dtype=np.float64)
        nonzero = np.abs(value[value != 0])
        # Inputs themselves must lie well inside float18's normal range; only cancellation may leave less.
        return cls(
            value, UNIT_ROUNDOFF * np.abs(value), bool(np.all(nonzero >= 2.0**-40))
        )

    @classmethod
    def of(cls, other):
        """A Python or NumPy number as the float18 the device rounds it to."""
        return other if isinstance(other, _Bound) else cls.input(other)

    # Slices are views as in NumPy, so that kernels update their arguments in place (`x[1:, :] -= ...`).
    def __getitem__(self, index):
        return _Bound(self.value[index], self.error[index], self.valid)

    def __setitem__(self, index, other):
        other = _Bound.of(other)
        self.value[index] = other.value
        self.error[index] = other.error
        self.valid = self.valid and other.valid

    def __neg__(self):
        return _Bound(-self.value, self.error.copy(), self.valid)

    def __sub__(self, other):
        return self + (-_Bound.of(other))

    def __rsub__(self, other):
        return _Bound.of(other) + (-self)

    def __radd__(self, other):
        return _Bound.of(other) + self

    def __rmul__(self, other):
        return _Bound.of(other) * self

    def __add__(self, other):
        other = _Bound.of(other)
        value = self.value + other.value
        propagated = self.error + other.error
        return _Bound(
            value,
            propagated
            + UNIT_ROUNDOFF * (np.abs(self.value) + np.abs(other.value) + propagated),
            self.valid and other.valid,
        )

    def __mul__(self, other):
        other = _Bound.of(other)
        value = self.value * other.value
        propagated = (
            np.abs(self.value) * other.error
            + self.error * np.abs(other.value)
            + self.error * other.error
        )
        return _Bound(
            value,
            propagated + UNIT_ROUNDOFF * (np.abs(value) + propagated),
            self.valid and other.valid,
        )

    def __matmul__(self, other):
        value = self.value @ other.value
        propagated = (
            np.abs(self.value) @ other.error
            + self.error @ np.abs(other.value)
            + self.error @ other.error
        )
        magnitude = np.abs(self.value) @ np.abs(other.value) + propagated
        local = MATMUL_ROUNDINGS * UNIT_ROUNDOFF * np.max(magnitude, initial=0)
        return _Bound(value, propagated + local, self.valid and other.valid)


class _Float18:
    """An array as the DPU computes it: every input and every result of an addition, subtraction or multiplication
    rounded to float18's 11 significant bits, nearest even. Slices are views, as in NumPy and _Bound."""

    def __init__(self, value):
        self.value = _Float18.rounded(value)

    @staticmethod
    def rounded(value):
        mantissa, exponent = np.frexp(np.asarray(value, dtype=np.float64))
        # The mantissa lies in [0.5, 1): 11 significant bits are steps of the unit roundoff.
        return np.ldexp(np.round(mantissa / UNIT_ROUNDOFF) * UNIT_ROUNDOFF, exponent)

    @classmethod
    def of(cls, other):
        return other if isinstance(other, _Float18) else cls(other)

    def __getitem__(self, index):
        view = _Float18.__new__(_Float18)
        view.value = self.value[index]
        return view

    def __setitem__(self, index, other):
        self.value[index] = _Float18.of(other).value

    def __neg__(self):
        return _Float18(-self.value)

    def __add__(self, other):
        return _Float18(self.value + _Float18.of(other).value)

    def __sub__(self, other):
        return _Float18(self.value - _Float18.of(other).value)

    def __mul__(self, other):
        return _Float18(self.value * _Float18.of(other).value)

    def __radd__(self, other):
        return _Float18.of(other) + self

    def __rsub__(self, other):
        return _Float18.of(other) - self

    def __rmul__(self, other):
        return _Float18.of(other) * self


def emulated_budget(kernel, inputs):
    """Roundings per output: those @p kernel loses run in float18 arithmetic (see _Float18) against float64, plus one,
    which the device may differ from that run by. Integer arguments, such as step counts, stay as they are."""

    def arrays(make):
        return [
            make(np.array(value, dtype=np.float64))
            if isinstance(value, np.ndarray) or isinstance(value, float)
            else value
            for value in inputs
        ]

    emulated = arrays(_Float18)
    reference = arrays(lambda value: value)
    emulated_result = kernel(*emulated)
    reference_result = kernel(*reference)
    pairs = {}
    if isinstance(emulated_result, _Float18):
        pairs["return"] = (emulated_result.value, reference_result)
    for i, argument in enumerate(emulated):
        if isinstance(argument, _Float18) and isinstance(inputs[i], np.ndarray):
            pairs[f"argument[{i}]"] = (argument.value, reference[i])
    budgets = {}
    for label, (value, expected) in pairs.items():
        peak = float(np.max(np.abs(expected), initial=0))
        error = float(np.max(np.abs(value - expected), initial=0))
        budgets[label] = (error / (UNIT_ROUNDOFF * peak) if peak else 0) + 1
    return budgets


def executed_budget(kernel, inputs):
    """Roundings per output, from running @p kernel on _Bound arguments; integer arguments, such as step counts, stay
    as they are."""
    arguments = [
        (
            _Bound.input(np.array(value, dtype=np.float64))
            if isinstance(value, np.ndarray) or isinstance(value, float)
            else value
        )
        for value in inputs
    ]
    result = kernel(*arguments)
    outputs = {}
    if isinstance(result, _Bound):
        outputs["return"] = result
    for i, argument in enumerate(arguments):
        if isinstance(argument, _Bound) and isinstance(inputs[i], np.ndarray):
            outputs[f"argument[{i}]"] = argument
    budgets = {}
    for label, bound in outputs.items():
        if not bound.valid:
            return None
        peak = float(np.max(np.abs(bound.value), initial=0))
        error = float(np.max(bound.error, initial=0))
        if not peak and error:
            return None
        budgets[label] = error / (UNIT_ROUNDOFF * peak) if peak else 0
    return budgets


def accuracy_budget(case, inputs, architecture, kernel=None):
    """Propagate absolute errors, including conditioning, under the tested Metis primitive model."""
    if case in ROUNDING_BUDGETS:
        return ROUNDING_BUDGETS[case]
    if case in EXECUTED_BUDGETS and kernel is not None and architecture == "metis":
        return executed_budget(kernel, inputs)
    if case in EMULATED_BUDGETS and kernel is not None and architecture == "metis":
        return emulated_budget(kernel, inputs)
    supported = {
        "polybench/atax",
        "polybench/bicg",
        "polybench/gesummv",
        "polybench/mvt",
        "polybench/gemm",
        "polybench/k2mm",
        "polybench/k3mm",
        "polybench/gemver",
    }
    if case not in supported or architecture != "metis":
        return None
    values = [_Bound.input(value) for value in inputs]
    if not all(value.valid for value in values):
        return None
    outputs = {}
    if case == "polybench/atax":
        a, x = values
        outputs["return"] = (a @ x) @ a
    elif case == "polybench/bicg":
        a, p, r = values
        outputs = {"return[0]": r @ a, "return[1]": a @ p}
    elif case == "polybench/gesummv":
        alpha, beta, a, b, x = values
        outputs["return"] = (alpha * a) @ x + (beta * b) @ x
    elif case == "polybench/mvt":
        x1, x2, y1, y2, a = values
        outputs = {"argument[0]": x1 + a @ y1, "argument[1]": x2 + y2 @ a}
    elif case == "polybench/gemm":
        alpha, beta, c, a, b = values
        outputs["argument[2]"] = (alpha * a) @ b + beta * c
    elif case == "polybench/k2mm":
        alpha, beta, a, b, c, d = values
        outputs["argument[5]"] = ((alpha * a) @ b) @ c + beta * d
    elif case == "polybench/k3mm":
        a, b, c, d = values
        outputs["return"] = ((a @ b) @ c) @ d
    else:
        alpha, beta, a, u1, v1, u2, v2, w, x, y, z = values

        def outer(u, v):
            return _Bound(u.value[:, None], u.error[:, None], u.valid) * _Bound(
                v.value[None, :], v.error[None, :], v.valid
            )

        a = a + (outer(u1, v1) + outer(u2, v2))
        x = x + (((beta * y) @ a) + z)
        w = w + ((alpha * a) @ x)
        outputs = {"argument[2]": a, "argument[7]": w, "argument[8]": x}
    budgets = {}
    for label, bound in outputs.items():
        if not bound.valid:
            return None
        peak = float(np.max(np.abs(bound.value), initial=0))
        error = float(np.max(bound.error, initial=0))
        if not peak and error:
            return None
        budgets[label] = error / (UNIT_ROUNDOFF * peak) if peak else 0
    return budgets


def discover(root=KERNELS):
    cases = {}
    for path in sorted(root.rglob("test_*.py")):
        relative = path.relative_to(root)
        name = path.stem.removeprefix("test_")
        key = relative.parent
        if key.name != name:
            key /= name
        cases[key.as_posix()] = path
    return cases


def parameters(module, size, overrides):
    params = dict(module.PARAMETERS["S" if size == "smoke" else size])
    if size == "smoke":
        params = {
            key: (
                min(value, 2 if key in TIME_PARAMETERS else 64)
                if isinstance(value, int) and not isinstance(value, bool)
                else value
            )
            for key, value in params.items()
        }
    unknown = overrides.keys() - params.keys()
    if unknown:
        raise ValueError(f"unknown parameter overrides: {sorted(unknown)}")
    return params | overrides


def float_inputs(value, dtype):
    if isinstance(value, np.ndarray):
        return value.astype(dtype) if value.dtype.kind == "f" else value.copy()
    if isinstance(value, (float, np.floating)):
        return dtype(value)
    if isinstance(value, tuple):
        return tuple(float_inputs(item, dtype) for item in value)
    if isinstance(value, list):
        return [float_inputs(item, dtype) for item in value]
    return copy.deepcopy(value)


def named_returns(initializer, values):
    source = textwrap.dedent(inspect.getsource(initializer))
    returns = [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Return)
    ]
    if len(returns) != 1:
        raise ValueError("initializer must have one named return")
    returned = returns[0]
    names = returned.elts if isinstance(returned, ast.Tuple) else [returned]
    if not all(isinstance(node, ast.Name) for node in names):
        raise ValueError("initializer must return variables, not expressions")
    values = values if isinstance(values, tuple) else (values,)
    if len(names) != len(values):
        raise ValueError("initializer return arity differs from its source")
    return {node.id: value for node, value in zip(names, values)}


def compare(actual, expected, label, observations):
    if expected is None:
        if actual is not None:
            raise AssertionError(f"{label}: expected None, got {type(actual).__name__}")
        return
    if isinstance(expected, (tuple, list)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise AssertionError(f"{label}: return structure differs")
        for i, (got, want) in enumerate(zip(actual, expected)):
            compare(got, want, f"{label}[{i}]", observations)
        return
    if isinstance(expected, np.ndarray) != isinstance(actual, np.ndarray):
        raise AssertionError(f"{label}: array/scalar structure differs")
    got, want = np.asarray(actual), np.asarray(expected)
    if got.shape != want.shape:
        raise AssertionError(f"{label}: shape {got.shape} != {want.shape}")
    if want.dtype.kind != "f":
        if got.dtype.kind != want.dtype.kind:
            raise AssertionError(f"{label}: dtype kind differs")
        np.testing.assert_array_equal(got, want, err_msg=label)
        return
    if got.dtype.kind != "f":
        raise AssertionError(f"{label}: expected floating result")
    finite = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), finite, err_msg=label)
    np.testing.assert_array_equal(got[~finite], want[~finite], err_msg=label)
    difference = np.abs(got[finite].astype(np.float64) - want[finite])
    error = float(np.max(difference, initial=0))
    peak = float(np.max(np.abs(want[finite]), initial=0))
    observations.append(
        {
            "value": label,
            "max_abs_error": error,
            "reference_peak": peak,
            "roundings": error / (UNIT_ROUNDOFF * peak) if peak else None,
        }
    )


def verify(actual, expected, actual_args, expected_args, budget, observations):
    compare(actual, expected, "return", observations)
    for i, (got, want) in enumerate(zip(actual_args, expected_args)):
        if isinstance(want, np.ndarray):
            compare(got, want, f"argument[{i}]", observations)
    different = [item for item in observations if item["max_abs_error"] > 0]
    if budget is None:
        return "unvalidated" if different else "pass"
    for item in different:
        allowed = budget.get(item["value"], 0) if isinstance(budget, dict) else budget
        if item["roundings"] is None or item["roundings"] > allowed:
            raise AssertionError(f"{item['value']}: {item}, budget {allowed} roundings")
    return "pass"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_environment():
    from docc.axelera import arch, device, register_docc_plugin

    register_docc_plugin()
    generation = arch()
    cards = device.cards()
    if not any(found == generation for _, found in cards):
        raise RuntimeError(f"no Axelera {generation} card; attached cards: {cards}")
    return generation


def load_case(case, size, overrides):
    sys.path.insert(0, str(UPSTREAM))
    from benchmarks.npbench.harness import (
        _build_kernel_args,
        _combine_params_with_init_returns,
        _filter_params_for_func,
    )

    path = discover()[case]
    module = importlib.import_module(
        ".".join(path.relative_to(UPSTREAM).with_suffix("").parts)
    )
    params = parameters(module, size, overrides)
    initialized = module.initialize(
        **_filter_params_for_func(module.initialize, params)
    )
    combined = _combine_params_with_init_returns(params, module.initialize, initialized)
    if not isinstance(combined, dict):
        # Upstream's regex misses parenthesized returns such as cholesky2's (A,).
        combined = params | named_returns(module.initialize, initialized)
    inputs = float_inputs(_build_kernel_args(module.kernel, combined), np.float32)
    return module, params, inputs


def axelera_program(kernel):
    from docc.python import native

    return native(
        kernel,
        target="axelera",
        symbolic_shapes=False,
        remote_tuning=False,
        debug_dump=True,
        instrumentation_mode="",
        capture_args=False,
    )


def hot_per_call(kernel, inputs):
    """Mean seconds per warm call, as the gym CLI measures its baselines: calls for a window of
    DOCC_MEASURE_WINDOW_US (default one second), at least three, each on fresh copies of the inputs made outside
    the timed region, since kernels update their arguments in place."""
    window = float(os.environ.get("DOCC_MEASURE_WINDOW_US", "1000000.0")) / 1e6
    times = []
    start = time.perf_counter()
    while len(times) < 3 or (
        time.perf_counter() - start < window and len(times) < 10000
    ):
        run_inputs = copy.deepcopy(inputs)
        begin = time.perf_counter()
        kernel(*run_inputs)
        times.append(time.perf_counter() - begin)
    return float(np.mean(times)), len(times)


def benchmark_case(args):
    from docc.benchmarks.perf import PerfControl

    case = args.cases[0]
    module, params, inputs = load_case(case, args.size, dict(args.param))
    reference_inputs = float_inputs(inputs, np.float64)
    expected = module.kernel(*reference_inputs)
    if args.numpy:
        architecture = "metis"
        inputs = float_inputs(inputs, np.float64)
        kernel = module.kernel
    else:
        architecture = check_environment()
        kernel = axelera_program(module.kernel).compile(
            *inputs, output_folder=str(args.output / "build")
        )
    warmup_inputs = copy.deepcopy(inputs)
    actual = kernel(*warmup_inputs)
    status = verify(
        actual,
        expected,
        warmup_inputs,
        reference_inputs,
        accuracy_budget(case, inputs, architecture, module.kernel),
        [],
    )
    if args.strict and status != "pass":
        raise AssertionError(f"{case}: accuracy budget missing ({status})")
    backend = "numpy" if args.numpy else "axelera"
    print(f"{case}: {backend}, {params}, verification={status}", flush=True)
    with PerfControl.from_env() as perf:
        # Daisy's manual mode takes the kernel's time from the benchmark, not from the whole command, which also
        # imports, compiles and verifies.
        if perf.mode == "manual":
            per_call, calls = hot_per_call(kernel, inputs)
            perf.write_measurement(duration_time=per_call, duration_unit="s")
            print(
                f"{backend} execution time: {per_call:.9f} seconds per call over {calls} calls",
                flush=True,
            )
            return 0
        for _ in range(args.runs):
            run_inputs = copy.deepcopy(inputs)
            with perf.measure():
                start = time.perf_counter()
                kernel(*run_inputs)
                elapsed = time.perf_counter() - start
            print(f"{backend} execution time: {elapsed:.9f} seconds", flush=True)
    return 0


def worker(args):
    folder = args.output
    result = {"case": args.cases[0], "stage": "environment"}

    def stage(name):
        result["stage"] = name
        write_json(folder / "progress.json", result)

    try:
        from docc.axelera import arch, dma_bytes, l2_traffic, plan, register_docc_plugin

        register_docc_plugin()
        result["architecture"] = arch()
        stage("initialize")
        module, params, inputs = load_case(args.cases[0], args.size, dict(args.param))
        result["parameters"] = params
        result["inputs"] = [
            (
                {"shape": list(value.shape), "dtype": str(value.dtype)}
                if isinstance(value, np.ndarray)
                else {
                    "type": type(value).__name__,
                    "value": value.item() if isinstance(value, np.generic) else value,
                }
            )
            for value in inputs
        ]
        stage("reference")
        reference_inputs = float_inputs(inputs, np.float64)
        expected = module.kernel(*reference_inputs)
        stage("frontend")
        program = axelera_program(module.kernel)
        program.to_sdfg(*inputs)
        stage("compile")
        start = time.perf_counter()
        compiled = program.compile(*inputs, output_folder=str(folder / "build"))
        result["compile_seconds"] = time.perf_counter() - start
        stage("execute")
        actual_inputs = copy.deepcopy(inputs)
        actual = compiled(*actual_inputs)
        stage("verify")
        result["outputs"] = []
        budget = accuracy_budget(
            args.cases[0], inputs, result["architecture"], module.kernel
        )
        result["budget_roundings"] = budget
        status = verify(
            actual, expected, actual_inputs, reference_inputs, budget, result["outputs"]
        )
        stage("timing")
        timings = []
        for _ in range(args.runs):
            run_inputs = copy.deepcopy(inputs)
            start = time.perf_counter()
            compiled(*run_inputs)
            timings.append(time.perf_counter() - start)
        result["end_to_end_seconds"] = timings
        result["median_seconds"] = statistics.median(timings)
        stage("metadata")
        result["modules"] = []
        for module_path in sorted((folder / "build").rglob("*.axs.py")):
            ddr = sum(dma_bytes(str(module_path)).values())
            planned = plan(str(module_path))
            result["modules"].append(
                {
                    "path": str(module_path.relative_to(folder)),
                    "ddr_bytes": ddr,
                    "l1_bytes": ddr + sum(l2_traffic(str(module_path)).values()),
                    "planned_bytes": planned["bytes"] if planned else None,
                }
            )
        result.update(status=status, stage="done")
    except (
        Exception
    ) as error:  # noqa: BLE001 -- Isolated case boundary; retain stage and traceback.
        result.update(
            status=f"{result['stage']}_error",
            error=f"{type(error).__name__}: {error}",
        )
        traceback.print_exc()
    write_json(folder / "result.json", result)
    return 0 if result["status"] in SUCCESS else 1


def run_process(command, log_path, timeout):
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        timed_out = False
        try:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The worker and its children have already exited.
            process.wait()
        return process.returncode, timed_out


def worker_result(folder, case, code, timed_out, runs, timeout):
    result = {"case": case, "stage": "startup"}
    progress = folder / "progress.json"
    if progress.exists():
        result = json.loads(progress.read_text())
        if not isinstance(result, dict) or result.get("case") != case:
            raise ValueError("invalid worker progress")
    if timed_out:
        return result | {"status": "timeout", "error": f"exceeded {timeout} seconds"}
    if code < 0:
        return result | {"status": "crash", "error": f"terminated by signal {-code}"}
    if not (folder / "result.json").exists():
        raise ValueError(f"worker exited {code} without a result")
    result = json.loads((folder / "result.json").read_text())
    if (
        not isinstance(result, dict)
        or result.get("case") != case
        or not isinstance(result.get("stage"), str)
        or not isinstance(result.get("status"), str)
    ):
        raise ValueError("invalid worker result")
    if result["status"] in SUCCESS:
        timings = result.get("end_to_end_seconds")
        if (
            code != 0
            or result["stage"] != "done"
            or not isinstance(timings, list)
            or len(timings) != runs
            or not all(
                type(value) in (int, float) and np.isfinite(value) and value > 0
                for value in timings
            )
        ):
            raise ValueError("invalid worker success or missing timings")
    elif result["status"] != f"{result['stage']}_error" or not result.get("error"):
        raise ValueError("invalid worker failure")
    return result


def run_case(case, args):
    directory = args.output / case
    directory.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=directory))
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        case,
        "--worker",
        "--size",
        args.size,
        "--runs",
        str(args.runs),
        "--output",
        str(folder),
    ]
    for key, value in args.param:
        command.extend(["--param", f"{key}={value}"])
    code, timed_out = run_process(command, folder / "stdout.log", args.timeout)
    try:
        result = worker_result(folder, case, code, timed_out, args.runs, args.timeout)
    except (OSError, ValueError) as error:
        result = {
            "case": case,
            "stage": "report",
            "status": "protocol_error",
            "error": str(error),
        }
    result["log"] = str((folder / "stdout.log").relative_to(args.output))
    return result


def report(results, args):
    counts = {
        status: sum(r["status"] == status for r in results)
        for status in sorted({r["status"] for r in results})
    }
    write_json(
        args.output / "results.json",
        {
            "target": "axelera",
            "size": args.size,
            "float_inputs": "float32",
            "reference": "NumPy, floating inputs promoted to float64",
            "summary": counts,
            "cases": results,
        },
    )
    lines = [
        "# Axelera NPBench compatibility survey",
        "",
        (
            f"Profile: `{args.size}`; float32 inputs, float64 NumPy reference. "
            "Timings include host/runtime/transfers; they are not device-only."
        ),
        "",
        (
            "Only exact results or results within an explicit operation budget pass. "
            "`unvalidated` means execution completed but an accuracy budget is missing."
        ),
        "",
        "| Case | Status | Stage | End-to-end ms | Error (roundings) | Detail | Log |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for result in results:
        elapsed = result.get("median_seconds")
        errors = [
            item["roundings"]
            for item in result.get("outputs", [])
            if item["roundings"] is not None
        ]
        detail = result.get("error", "").replace("\n", " ").replace("|", r"\|")[:180]
        milliseconds = f"{1000 * elapsed:.3f}" if elapsed is not None else "-"
        roundings = f"{max(errors):.3f}" if errors else "-"
        lines.append(
            f"| {result['case']} | {result['status']} | {result['stage']} | "
            f"{milliseconds} | {roundings} | {detail} | [log]({result['log']}) |"
        )
    lines += ["", f"Summary: {counts}", ""]
    (args.output / "results.md").write_text("\n".join(lines))
    return "\n".join(lines)


def override(value):
    try:
        key, number = value.split("=", 1)
        return key, int(number)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected PARAMETER=INTEGER") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="case IDs from --list; default: all")
    parser.add_argument(
        "--list",
        action="store_true",
        help="list without importing kernels or accessing hardware",
    )
    parser.add_argument(
        "--size", choices=["smoke", "S", "M", "L", "paper"], default="smoke"
    )
    parser.add_argument(
        "--param",
        action="append",
        type=override,
        default=[],
        help="explicit override; single case only",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="time one kernel directly with Daisy perf control; failures propagate",
    )
    parser.add_argument(
        "--numpy",
        action="store_true",
        help="float64 CPU baseline for --benchmark, without SDK/device access",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120,
        help="seconds per isolated case, including compilation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "npbench-results",
    )
    parser.add_argument(
        "--strict", action="store_true", help="fail unless every selected case passes"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    cases = discover()
    if args.list:
        print("\n".join(cases))
        return 0
    if not cases:
        parser.error(
            f"no upstream kernels found under {KERNELS}; initialize submodules"
        )
    if args.runs < 1 or not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--runs and --timeout must be positive")
    if set(args.cases) - cases.keys():
        parser.error(f"unknown cases: {sorted(set(args.cases) - cases.keys())}")
    args.cases = args.cases or list(cases)
    if (args.param or args.worker or args.benchmark) and len(args.cases) != 1:
        parser.error("--param, --worker and --benchmark require exactly one case")
    if args.numpy and not args.benchmark:
        parser.error("--numpy requires --benchmark")
    if args.benchmark and args.worker:
        parser.error("--benchmark and --worker are mutually exclusive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.benchmark:
        return benchmark_case(args)
    if args.worker:
        return worker(args)
    check_environment()
    results = []
    for case in args.cases:
        result = run_case(case, args)
        results.append(result)
        report(results, args)
        print(f"{case}: {result['status']} ({result['stage']})", flush=True)
    print(report(results, args))
    return int(
        any(
            result["status"] in {"protocol_error", "environment_error"}
            or (args.strict and result["status"] != "pass")
            for result in results
        )
    )


if __name__ == "__main__":
    sys.exit(main())

"""Times AxScript modules on a Metis card with the Voyager SDK's own device-cycle profiler, so that docc's modules and
Axelera's hand-written ops are measured alike.

The profiler is the one the SDK's ``model_axscript/llm/evaluation/layer_benchmark.py`` uses: alto compiles the module
for the device, the runtime runs it ``iterations`` times under ``ProfilingLevel.DEVICE_MAIN``, and the median of the
AI cores' cycle counters divided by the core clock (800 MHz on Metis) is the time of one run, without the host. It
reports nothing for kernels too short to sample, such as a norm of one row, and nothing on four cores; such cases
report no time.

The harness imports the SDK's test utilities and model tree, so it needs a Voyager SDK checkout: ``VOYAGER_SDK``, or
else the checkout whose virtual environment runs Python. It must run from inside a git repository, as the profiler
records the commit, and not while a docc module holds the card (one connection at a time).
"""

from __future__ import annotations

import gc
import importlib.util
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The test suite's measures: traffic_testing, axelera_testing.
sys.path.append(str(Path(__file__).resolve().parents[1] / "python" / "tests"))

PWORD = 64
FLOAT18_EPS = 2.0**-11


def sdk_root() -> Path:
    """The Voyager SDK checkout: ``VOYAGER_SDK``, or the one whose virtual environment runs Python."""
    root = Path(os.environ.get("VOYAGER_SDK", Path(sys.prefix).parent))
    if (
        not (root / "model_axscript").is_dir()
        or not (root / "tests" / "integration" / "alto").is_dir()
    ):
        raise RuntimeError(f"no Voyager SDK checkout at {root}; set VOYAGER_SDK")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


@dataclass
class Timing:
    """One module's time on the card, the cores it ran on, and its results."""

    us: float | None
    cores: int
    outputs: list[np.ndarray]


def profile(
    module,
    inputs: list[np.ndarray],
    *,
    cores: int = 1,
    tiling_injection: bool = True,
    iterations: int = 100,
    out_dir: Path | None = None,
) -> Timing:
    """Compiles the alto IRModule ``module`` for a Metis card on ``cores`` AI cores, runs it on ``inputs`` (in PWORD
    shape) under the profiler, and returns its time. ``tiling_injection`` is alto's, which docc's modules turn off as
    they manage L1 themselves."""
    sdk_root()
    from axelera.compiler.alto.compiler.config import (
        AltoConfig,
        AltoRuntimeConfig,
        HardwareGeneration,
        ProfilingLevel,
        Target,
    )
    from model_axscript.llm.evaluation import layer_benchmark
    from tests.integration.alto.utils import compile_and_run

    out_dir = Path(out_dir or tempfile.mkdtemp(prefix="docc_benchmark_"))
    config = AltoConfig(
        output_dir=out_dir,
        generation=HardwareGeneration.OMEGA,
        target=Target.DEVICE,
        num_cores=cores,
        enable_tiling_injection=tiling_injection,
        enable_llm_support=True,
        assign_unique_input_pools=True,
        assign_unique_output_pools=True,
        unpack_axm_archive=True,
        clean_output_dir=True,
        emit_atex_artifacts=True,
    )
    runtime = AltoRuntimeConfig(
        profiling_levels=[ProfilingLevel.DEVICE_MAIN],
        iterations=iterations,
        profiling_output_dir=out_dir,
    )
    # The profiler now and then collects no stats from a run that worked; a second run does, once the first has
    # released the device, which the exception's frames hold until its handler ends.
    for attempt in range(2):
        try:
            _, outputs = compile_and_run(
                module, config, config_runtime=runtime, inputs=inputs
            )
            break
        except AssertionError:
            if attempt == 1:
                raise
        gc.collect()
        time.sleep(5)
    try:
        us = layer_benchmark._read_cycles(out_dir, HardwareGeneration.OMEGA)["us"]
    except (AssertionError, RuntimeError):
        us = None
    return Timing(us, cores, [np.asarray(output) for output in outputs])


@dataclass
class DoccModule:
    """A program docc compiled for Metis: its alto IRModule, the cores it splits over, whether alto may tile it, and
    its arguments (name, role, element count, PWORD shape) in the order the module takes them.
    """

    module: object
    cores: int
    tiling_injection: bool
    arguments: list[tuple]
    # The bytes it moves against the I/O lower bounds, as the test suite records them (see traffic()).
    traffic: object = None
    # The AxScript file docc generated.
    path: str = ""
    # docc's compiled program, which runs the module through docc's runtime when called (NumPy frontend only).
    compiled: object = None

    def inputs(self, **values: np.ndarray) -> list[np.ndarray]:
        """The module's inputs in its order and PWORD shapes, from ``values`` by argument name."""
        inputs = []
        for name, role, _, shape in self.arguments:
            if role == "in":
                value = np.asarray(values[name])
                # Prepared weights' slices stay int8; everything else is float32.
                dtype = np.int8 if value.dtype == np.int8 else np.float32
                inputs.append(
                    np.ascontiguousarray(value, dtype=dtype).reshape(*shape, PWORD)
                )
        return inputs

    def profile(self, iterations: int = 100, **values: np.ndarray) -> Timing:
        """profile() of this module on ``values``, its outputs in their logical shapes."""
        timing = profile(
            self.module,
            self.inputs(**values),
            cores=self.cores,
            tiling_injection=self.tiling_injection,
            iterations=iterations,
        )
        shapes = [shape for _, role, _, shape in self.arguments if role == "out"]
        timing.outputs = [
            output.reshape(*shape[:-1], shape[-1] * PWORD)
            for output, shape in zip(timing.outputs, shapes)
        ]
        return timing


_LOADED = 0


def release_card():
    """Closes docc's runtime worker, if one runs, so that the profiler can connect to the card."""
    from docc.axelera import device

    if device._Worker._alive is not None:
        device._Worker._alive.close()


def docc_module(
    fn, *args: np.ndarray, cores: int | None = None, **options
) -> DoccModule:
    """``fn`` compiled by docc's NumPy frontend for Metis on ``args``, on ``cores`` AI cores (by default all), with
    further docc ``options`` such as ``contraction_precision``; not run."""
    from docc.axelera import register_docc_plugin
    from docc.python import native

    register_docc_plugin()
    if cores:
        options["axelera.num_cores"] = cores
    with _dumping() as folder:
        compiled = native(
            fn, target="axelera", symbolic_shapes=False, **options
        ).compile(*args)
    module = _load_dumped(folder)
    module.compiled = compiled
    return module


@contextmanager
def _dumping():
    """A fresh folder that docc compiles into while the context lasts, dumping its SDFGs, among them the frontend's,
    from which traffic() computes the I/O lower bounds."""
    folder = tempfile.mkdtemp(prefix="docc_benchmark_")
    previous = {key: os.environ.get(key) for key in ("DOCC_TMP", "DOCC_DEBUG")}
    os.environ["DOCC_TMP"] = folder
    os.environ["DOCC_DEBUG"] = "dump"
    try:
        yield folder
    finally:
        for key, value in previous.items():
            if value is None:
                del os.environ[key]
            else:
                os.environ[key] = value


def _load_dumped(folder: str) -> DoccModule:
    modules = sorted(Path(folder).rglob("*.axs.py"))
    if len(modules) != 1:
        raise RuntimeError(f"{len(modules)} AxScript modules compiled, expected 1")
    module = _load(str(modules[0]))
    module.traffic = traffic(modules[0])
    return module


def traffic(module_path):
    """The traffic of the docc module at ``module_path`` as the test suite measures it (``traffic_testing``): the bytes
    it moves between the cores' L1 and DDR or L2, the plan, and the I/O lower bounds in bytes of the program it
    planned on the cores' L1 (and on the chip, for DDR), which the module records; None without them.
    """
    from docc.axelera import dma_bytes, l2_traffic
    from traffic_testing import Traffic, lower_bounds, planned_bytes

    module_path = str(module_path)
    bound_ddr, bound_l1 = lower_bounds(module_path)
    if bound_ddr is None:
        return None
    ddr = sum(dma_bytes(module_path).values())
    return Traffic(
        bound_ddr=bound_ddr,
        bound_l1=bound_l1,
        planned=planned_bytes(module_path),
        ddr=ddr,
        l1=ddr + sum(l2_traffic(module_path).values()),
    )


def torch_module(model, *inputs, cores: int | None = None, **options) -> DoccModule:
    """``model`` compiled by docc's PyTorch frontend (torch.compile) for Metis on ``inputs``, on ``cores`` AI cores
    (by default all), with further docc ``options``. With an Ozaki contraction precision, the module takes the
    weights of its linear layers as int8 slices prepared on the host (see ``docc.axelera.prepared_weights``).
    torch.compile compiles on the first call, which runs on the card; the card is released again for profiling.
    """
    import torch
    from docc.axelera import device, register_docc_plugin

    register_docc_plugin()
    options = {
        "target": "axelera",
        "symbolic_shapes": False,
        **options,
    }
    if cores:
        options["axelera.num_cores"] = cores
    try:
        with _dumping() as folder:
            torch._dynamo.reset()
            with torch.no_grad():
                torch.compile(model, backend="docc", options=options)(*inputs)
    finally:
        if device._Worker._alive is not None:
            device._Worker._alive.close()
    return _load_dumped(folder)


def _load(lib_path: str) -> DoccModule:
    """The docc module at ``lib_path``, loaded for alto."""
    global _LOADED
    # alto parses the module's source through its module object, which must stay registered.
    _LOADED += 1
    name = f"_docc_benchmark_{_LOADED}"
    spec = importlib.util.spec_from_file_location(name, lib_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    function = os.path.basename(lib_path).split(".")[0]
    return DoccModule(
        getattr(module, function),
        module._docc_num_cores,
        getattr(module, "_docc_tiling_injection", True),
        list(module._docc_arguments),
        path=lib_path,
    )


def roundings(actual, expected) -> float:
    """The largest error of ``actual`` against ``expected``, in float18 unit roundoffs of the largest result."""
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    return float(np.abs(actual - expected).max() / np.abs(expected).max() / FLOAT18_EPS)

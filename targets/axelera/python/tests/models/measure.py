"""Compiling a PyTorch module for Axelera and measuring the traffic of the module docc emits against the I/O lower
bounds at two levels of the memory hierarchy:

- DDR: bytes between DDR and the chip, with L2 and every core's L1 as fast memory;
- L1: bytes between the cores' L1 and DDR or L2, with only the L1s as fast memory.

The module's traffic at each level is what docc counted when it emitted it (``_docc_dma_bytes``, ``_docc_l2_bytes``),
and its plan is the partition it was scheduled by (``_docc_plan``).
"""

import glob
import os
import tempfile
import time
from dataclasses import dataclass

import torch
from docc.axelera import dma_bytes, l1_traffic, plan
from traffic_testing import Traffic, lower_bounds

# Every measurement of the session, by case, for the summary the conftest prints.
RESULTS = {}


@dataclass
class Measurement:
    name: str
    cores: int
    seconds: float
    error: float  # max |actual - expected| / max |expected|
    modules: int  # AxScript modules emitted; more than one means torch.compile broke the graph
    ddr: int = 0  # bytes the module moves between DDR and the AI cores
    l1: int = 0  # bytes the module moves between the cores' L1 and DDR or L2
    planned: dict | None = None
    bound_ddr: int | None = None
    bound_l1: int | None = None

    @property
    def planned_bytes(self):
        return self.planned["bytes"] if self.planned and self.planned["programs"] else 0

    @property
    def traffic(self):
        return Traffic(
            bound_ddr=self.bound_ddr,
            bound_l1=self.bound_l1,
            planned=self.planned_bytes or None,
            ddr=self.ddr,
            l1=self.l1,
        )

    @property
    def ddr_ratio(self):
        return self.ddr / self.bound_ddr if self.bound_ddr else None

    @property
    def l1_ratio(self):
        return self.l1 / self.bound_l1 if self.bound_l1 else None

    @property
    def plan_ratio(self):
        return self.l1 / self.planned_bytes if self.planned_bytes else None


def measure(name, model, inputs, cores):
    """Compiles ``model`` for ``cores`` AI cores, runs it on ``inputs`` and measures it; see :class:`Measurement`."""
    options = {
        "target": "axelera",
        "symbolic_shapes": False,
        "axelera.num_cores": cores,
        "debug_dump": True,
    }
    torch._dynamo.reset()
    previous = os.environ.get("DOCC_TMP")
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        os.environ["DOCC_TMP"] = folder
        try:
            start = time.perf_counter()
            actual = torch.compile(model, backend="docc", options=options)(*inputs)
            seconds = time.perf_counter() - start
            expected = model(*inputs)
            error = ((actual - expected).abs().max() / expected.abs().max()).item()
            modules = glob.glob(os.path.join(folder, "*", "*.axs.py"))
            result = Measurement(name, cores, seconds, error, len(modules))
            RESULTS[name] = result
            if len(modules) != 1:
                return result
            (module,) = modules
            result.ddr = sum(dma_bytes(module).values())
            result.l1 = l1_traffic(module)
            result.planned = plan(module)
            result.bound_ddr, result.bound_l1 = lower_bounds(module)
            return result
        finally:
            torch._dynamo.reset()
            if previous is None:
                os.environ.pop("DOCC_TMP", None)
            else:
                os.environ["DOCC_TMP"] = previous

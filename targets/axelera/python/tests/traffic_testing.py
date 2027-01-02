"""The traffic of the AxScript module a test compiles, against the plan and the I/O lower bounds.

The ``traffic`` fixture (see conftest.py) makes docc dump what it compiles in the test, and ``traffic.check(expected)``
measures the one module dumped and compares it with ``expected`` exactly, so that a change shows whether it is
better or worse. A case without ``expected`` fails with its measured traffic, ready to be pasted next to the case.

Two levels of the memory hierarchy are measured:

- DDR: bytes between DDR and the chip, with L2 and every core's L1 as fast memory;
- L1: bytes between the cores' L1 and DDR or L2, with only the L1s as fast memory.

The realized traffic is what docc counted when it emitted the module (``_docc_dma_bytes``, ``_docc_l2_bytes``), the
planned traffic what the partition it was scheduled by moves (``_docc_plan``), and the bounds are the I/O lower
bounds in bytes of the program it planned (with Ozaki's int8 slices), on the fast memory of each level, which the
scheduler records with the plan.
"""

import glob
import os
from dataclasses import dataclass, fields

import pytest
from docc.axelera import dma_bytes, l1_traffic, plan


@dataclass(frozen=True)
class Traffic:
    bound_ddr: int  # The I/O lower bound at the DDR level
    bound_l1: int  # The I/O lower bound at the L1 level
    planned: (
        int | None
    )  # bytes the plan moves at the L1 level; None if the scheduler planned nothing
    ddr: int  # bytes the module moves between DDR and the AI cores
    l1: int  # bytes the module moves between the cores' L1 and DDR or L2

    def ratios(self):
        planned = f"{self.l1 / self.planned:.3f}" if self.planned else "-"
        return (
            f"DDR {self.ddr / self.bound_ddr:.3f} x bound, L1 {self.l1 / self.bound_l1:.3f} x bound, "
            f"L1 {planned} x plan"
        )


def lower_bounds(module):
    """The I/O lower bounds on the bytes any schedule moves at the DDR and the L1 level, which the scheduler recorded
    in the plan of ``module`` (``_docc_plan``) for the program it planned, each array weighing its elements' bytes;
    (None, None) without them."""
    planned = plan(module)
    bounds = planned.get("bounds") if planned else None
    if not bounds:
        return None, None
    # The schedule's levels from the outermost: with L2, its first bound counts every L1 and L2 as fast memory.
    return bounds[0], bounds[-1]


def planned_bytes(module):
    planned = plan(module)
    return planned["bytes"] if planned and planned["programs"] else None


def measure(folder):
    """The traffic of the one AxScript module docc dumped into ``folder``."""
    modules = glob.glob(os.path.join(folder, "*", "*.axs.py"))
    assert len(modules) == 1, f"{len(modules)} AxScript modules compiled, expected 1"
    (module,) = modules
    bound_ddr, bound_l1 = lower_bounds(module)
    if bound_ddr is None:
        pytest.skip("the scheduler recorded no bounds: the program has no SCoP")
    ddr = sum(dma_bytes(module).values())
    return Traffic(
        bound_ddr=bound_ddr,
        bound_l1=bound_l1,
        planned=planned_bytes(module),
        ddr=ddr,
        l1=l1_traffic(module),
    )


def _change(name, expected, actual):
    if name.startswith("bound"):
        return f"{name}: {expected} -> {actual} (the bound changed)"
    if expected is None or actual is None:
        return f"{name}: {expected} -> {actual}"
    verdict = "better" if actual < expected else "worse"
    return f"{name}: {expected} -> {actual} ({verdict} by {abs(actual - expected) / expected:.1%})"


def assert_traffic(actual: Traffic, expected: Traffic | None):
    """Fails unless ``actual`` is exactly ``expected``, naming each change and whether it is better or worse."""
    record = f"record it as: traffic={actual!r}"
    if expected is None:
        pytest.fail(f"no traffic recorded ({actual.ratios()}); {record}")
    changes = [
        _change(f.name, getattr(expected, f.name), getattr(actual, f.name))
        for f in fields(Traffic)
        if getattr(expected, f.name) != getattr(actual, f.name)
    ]
    if changes:
        pytest.fail(
            "traffic changed: "
            + "; ".join(changes)
            + f"\n  was {expected.ratios()}\n  now {actual.ratios()}\n  {record}"
        )


class TrafficCheck:
    def __init__(self, folder):
        self.folder = folder

    def check(self, expected: Traffic | None):
        assert_traffic(measure(self.folder), expected)

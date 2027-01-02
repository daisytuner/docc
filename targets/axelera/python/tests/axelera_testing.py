"""Helpers shared by the Axelera target's tests.

The tests build every AxScript module docc generates with alto and run it on a Metis card; without one, the suite
fails (see conftest.py).
"""

import json
from dataclasses import dataclass

import numpy as np
import pytest
from docc.axelera import arch, dma_bytes, l1_traffic, plan
from docc.python import native

# The DPU computes in float18 (10 mantissa bits); the tests budget errors in its unit roundoff.
FLOAT18_EPS = 2.0**-11
# A float matmul on the MVM errs by 3 float18 roundings of its largest result, and on Metis by 2 x 2.5 more, from the
# lookup tables' reciprocals of the operands' scales (see dataflow/test_matmul.py).
MATMUL_ROUNDINGS = 3 + (2 * 2.5 if arch() == "metis" else 0)


def round_float18(value):
    """``value`` rounded to float18 and held in float32, as a Metis card's DPU rounds every value it casts to float18:
    10 mantissa bits rounded to nearest even, ±inf from exponent 64 on, and 0 below exponent -62, the smallest normal
    one, as float18 has no subnormals. alto's ``np_round_float32_to_float18`` keeps exponent -63 too; the card does
    not."""
    x = np.asarray(value, dtype=np.float32)
    bits = x.view(np.uint32)
    # Round the 23 mantissa bits to 10, ties to even; a carry moves into the exponent as rounding up does.
    rounded = (bits + np.uint32(0xFFF) + ((bits >> 13) & 1)) & np.uint32(0xFFFFE000)
    biased = bits & np.uint32(0x7F800000)
    if (
        biased.size
        and biased.min() >= np.uint32(65 << 23)
        and biased.max() < np.uint32(191 << 23)
    ):
        return rounded.view(np.float32)
    exponent = (biased >> 23).astype(np.int32) - 127
    result = rounded.view(np.float32).copy()
    sign = np.where(bits >> 31, np.float32(-1), np.float32(1))
    result = np.where(exponent >= 64, sign * np.float32(np.inf), result)
    result = np.where(exponent < -62, np.float32(0), result)
    return np.where(np.isnan(x), x, result).astype(np.float32)


def not_yet(reason, raises=Exception):
    """Marks a test of a feature the target lacks; it fails once the feature works, so the mark gets removed."""
    return pytest.mark.xfail(reason=reason, raises=raises, strict=True)


def not_production_grade(reason):
    """Skips a test that is not production-grade yet: fast, on the default cores, within a measured precision budget.
    The marks are the to-do list (``pytest -rs``)."""
    return pytest.mark.skip(reason=f"not production-grade: {reason}")


def axelera(fn, cores=None, arch=None, min_core_pwords=None):
    """``fn`` compiled for Axelera, its datapaths split over ``cores`` AI cores (by default all) of the
    generation ``arch`` (such as "metis"; by default DOCC_AXELERA_ARCH, else Metis), run on a card of that
    generation. ``min_core_pwords`` lowers the PWORDs a core takes at least of a datapath's row, so that small
    rows split too."""
    options = {}
    if cores:
        options["axelera.num_cores"] = cores
    if arch:
        options["axelera.arch"] = arch
    if min_core_pwords:
        options["axelera.min_core_pwords"] = min_core_pwords
    return native(
        fn,
        target="axelera",
        symbolic_shapes=False,
        **options,
    )


def mvm_matmuls(sdfg):
    """The MatMul nodes of ``sdfg``, a docc SDFG or its JSON, that run on the MVM."""
    count = 0
    pending = [json.loads(sdfg if isinstance(sdfg, str) else sdfg.to_json())]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            count += (
                node.get("code") == "ml::MatMul"
                and node.get("implementation_type") == "AXELERA"
            )
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return count


def assert_streaming_traffic(module_path, max_bytes):
    """No more traffic than reading the inputs and writing the result once, including the planned traffic."""
    ddr = sum(dma_bytes(module_path).values())
    l1 = l1_traffic(module_path)
    assert (
        ddr <= max_bytes
    ), f"DDR moves {ddr} bytes, streaming needs at most {max_bytes}"
    assert l1 <= max_bytes, f"L1 moves {l1} bytes, streaming needs at most {max_bytes}"
    planned = plan(module_path)
    assert planned and planned["programs"], "no streaming schedule planned"
    assert (
        planned["bytes"] <= max_bytes
    ), f"plan moves {planned['bytes']} bytes, streaming needs at most {max_bytes}"


def uniform(*shape, low=0.0, high=1.0, seed=0):
    """float32 values drawn uniformly from [low, high)."""
    rng = np.random.default_rng(seed)
    return (low + (high - low) * rng.random(shape, dtype=np.float32)).astype(np.float32)


def float18_uniform(*shape, low=0.0, high=1.0, seed=0):
    """float18s, held in float32, drawn uniformly from [low, high)."""
    return round_float18(uniform(*shape, low=low, high=high, seed=seed))


def small_integers(n, seed=0):
    """``n`` integers in [0, 4), whose sums float18 holds exactly up to n = 682, in whichever order."""
    return np.random.default_rng(seed).integers(0, 4, n).astype(np.float32)


def operand(kind, n=512):
    """``n`` "signed" values in [-1, 1), or "positive" ones in [0.5, 1.5), the domain of sqrt and the logarithms."""
    if kind == "signed":
        return uniform(n, low=-1.0)
    return uniform(n, low=0.5, high=1.5, seed=1)


@dataclass(frozen=True)
class Budget:
    """The error a result may have, in float18 unit roundoffs (FLOAT18_EPS): ``rel * |y| + abs + per_x * |x| * |y|``
    for the exact result y of the first operand x."""

    rel: float = 0.0
    abs: float = 0.0
    per_x: float = 0.0


EXACT = Budget()


def assert_within(name, actual, exact, budget, *operands):
    """Checks every element of ``actual`` against the float64 result ``exact`` of ``name`` on ``operands``."""
    actual, exact = np.asarray(actual, np.float64), np.asarray(exact, np.float64)
    if budget == EXACT:
        np.testing.assert_array_equal(actual, exact)
        return
    x = np.asarray(operands[0], np.float64)
    error = np.abs(actual - exact) / FLOAT18_EPS
    allowed = (
        budget.rel * np.abs(exact)
        + budget.abs
        + budget.per_x * np.abs(x) * np.abs(exact)
    )
    # The largest excess, not the largest ratio: an exact 0 allows no error at all.
    worst = np.argmax(error - allowed)
    arguments = ", ".join(f"{np.asarray(o).flat[worst]:.6g}" for o in operands)
    assert error[worst] <= allowed[worst], (
        f"{name}({arguments}) = {actual[worst]:.6g}, exact {exact[worst]:.6g}: errs by {error[worst]:.3g} u, "
        f"allowed {allowed[worst]:.3g} u"
    )


def float18_octaves(low, high, signed=False, where=None, per_octave=64, seed=0):
    """Exact float18s, ``per_octave`` random ones of every octave [2^e, 2^(e + 1)) for e in [low, high), both octaves'
    ends included, and their negations if ``signed``; those ``where`` holds for, padded to a whole number of PWORDs
    with 1."""
    rng = np.random.default_rng(seed)
    exponents = np.arange(low, high)
    mantissas = rng.integers(0, 1024, size=(len(exponents), per_octave))
    mantissas[:, 0], mantissas[:, -1] = 0, 1023
    values = np.ldexp(1.0 + mantissas / 1024.0, exponents[:, None]).ravel()
    if signed:
        values = np.concatenate([values, -values])
    if where is not None:
        values = values[where(values)]
    pad = -len(values) % 64
    return np.concatenate([values, np.ones(pad)]).astype(np.float32)

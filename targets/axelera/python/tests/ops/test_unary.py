"""Unary operations over the whole float18 range, within budgets of float18 unit roundoffs (u = 2^-11; a correctly
rounded result errs by at most 1 u) measured on a Metis card.

The operands are exact float18s, 64 of every octave of the operation's domain, so that the budgets cover the range
reduction of the lookup tables and not the rounding of the operands. Metis's DPU has none of the functions recip,
rsqrt, sqrt, log2 and exp2: docc computes them with lookup tables, which err by up to 2.5 u on all float18s
(docc-axelera's docs/architecture.md). A budget allows ``(rel * |y| + abs + per_x * |x| * |y|) * u`` for the exact result y:
- the logarithms err absolutely near x = 1, where their result vanishes;
- exp(x) is exp2(x * log2(e)) on every generation: float18's log2(e) errs by 0.44 u and rounding the product by up
  to 1 u, each of which the exponent turns into |x| u.
"""

import numpy as np
import pytest
from axelera_testing import (
    EXACT,
    Budget,
    assert_streaming_traffic,
    assert_within,
    axelera,
    float18_octaves,
)


def _neg(x):
    return -x


def _abs(x):
    return np.abs(x)


def _relu(x):
    return np.maximum(x, 0.0)


def _scale(x):
    return x * 2.0


def _one_minus(x):
    return 1.0 - x


def _recip(x):
    return 1.0 / x


def _sqrt(x):
    return np.sqrt(x)


def _rsqrt(x):
    return x**-0.5


def _sqrt_plus_one(x):
    return np.sqrt(x) + 1.0


def _cube(x):
    return x**3


def _inverse_square(x):
    return x**-2


def _exp(x):
    return np.exp(x)


def _exp2(x):
    return np.exp2(x)


def _log(x):
    return np.log(x)


def _log2(x):
    return np.log2(x)


def _log10(x):
    return np.log10(x)


def _log1p(x):
    return np.log1p(x)


def _expm1(x):
    return np.expm1(x)


def _all(signed):
    return lambda: float18_octaves(-62, 64, signed=signed)


# Each operation: its function, its float64 reference, its operands, where its results are float18s, and its budget.
_UNARY = {
    "neg": (_neg, np.negative, _all(True), EXACT),
    "abs": (_abs, np.abs, _all(True), EXACT),
    "relu": (_relu, lambda x: np.maximum(x, 0.0), _all(True), EXACT),
    "scale": (
        _scale,
        lambda x: x * 2.0,
        lambda: float18_octaves(-62, 63, signed=True),
        EXACT,
    ),
    # One rounding.
    "one_minus": (_one_minus, lambda x: 1.0 - x, _all(True), Budget(rel=1)),
    "recip": (
        _recip,
        lambda x: 1.0 / x,
        lambda: float18_octaves(-62, 62, signed=True),
        Budget(rel=2.5),
    ),
    "sqrt": (_sqrt, np.sqrt, _all(False), Budget(rel=2.5)),
    "rsqrt": (_rsqrt, lambda x: x**-0.5, _all(False), Budget(rel=2.5)),
    # sqrt's 2.5 u, and rounding the sum; on Metis, the tables of sqrt subtract the 1 the addition loads too.
    "sqrt_plus_one": (
        _sqrt_plus_one,
        lambda x: np.sqrt(x) + 1.0,
        _all(False),
        Budget(rel=3.5),
    ),
    # Two roundings.
    "cube": (
        _cube,
        lambda x: x**3,
        lambda: float18_octaves(-20, 21, signed=True),
        Budget(rel=2),
    ),
    # Rounding x * x, and the reciprocal's 2.5 u.
    "inverse_square": (
        _inverse_square,
        lambda x: x**-2.0,
        lambda: float18_octaves(-31, 31),
        Budget(rel=3.5),
    ),
    # exp2's 2 u, and (1 + 0.44) |x| u from log2(e) and the product (see above).
    "exp": (
        _exp,
        np.exp,
        lambda: float18_octaves(-62, 6, signed=True, where=lambda x: np.abs(x) <= 42),
        Budget(rel=2.5, per_x=1.5),
    ),
    "exp2": (
        _exp2,
        np.exp2,
        lambda: float18_octaves(-62, 6, signed=True, where=lambda x: x >= -62),
        Budget(rel=2),
    ),
    # log2's budget, and rounding log2(x) * ln(2) and ln(2).
    "log": (_log, np.log, _all(False), Budget(rel=3, abs=2.5)),
    "log2": (_log2, np.log2, _all(False), Budget(rel=2, abs=1.5)),
    # log2(x) * log10(2), so log's budget.
    "log10": (_log10, np.log10, _all(False), Budget(rel=3, abs=2.5)),
    # log(1 + x): log's budget, and rounding 1 + x, which log turns into 1 u absolutely. So it loses arguments below
    # 2^-12, which 1 + x rounds away, as tanh does.
    "log1p": (
        _log1p,
        np.log1p,
        lambda: float18_octaves(-62, 64, signed=True, where=lambda x: x > -1),
        Budget(rel=3, abs=3.5),
    ),
    # exp(x) - 1 for |x| < 1, where it differs from exp: exp's budget of e^x = y + 1, and rounding the difference.
    "expm1": (
        _expm1,
        np.expm1,
        lambda: float18_octaves(-62, 0, signed=True),
        Budget(rel=3.5, abs=4, per_x=1.5),
    ),
}


@pytest.mark.parametrize("op", sorted(_UNARY))
def test_unary_op_within_budget(op):
    fn, reference, operands, budget = _UNARY[op]
    x = operands()
    assert_within(op, axelera(fn)(x), reference(x.astype(np.float64)), budget, x)


def _clip(x):
    return np.clip(x, -0.5, 1.0)


def _clip_reversed(x):
    return np.clip(x, 1.0, -0.5)


@pytest.mark.parametrize(
    ("fn", "lower", "upper"),
    [(_clip, -0.5, 1.0), (_clip_reversed, 1.0, -0.5)],
    ids=["bounds", "reversed_bounds"],
)
def test_clip_is_exact_and_streams_once(fn, lower, upper):
    x = np.concatenate(
        [float18_octaves(-62, 64, signed=True), np.zeros(256, np.float32)]
    )
    program = axelera(fn)
    compiled = program.compile(x)
    actual = compiled(x)
    np.testing.assert_array_equal(actual, np.clip(x, lower, upper))
    assert_streaming_traffic(compiled.lib_path, x.nbytes + actual.nbytes)


@pytest.mark.parametrize(
    ("exponent", "budget"),
    [(0, EXACT), (1, EXACT), (8, Budget(rel=7)), (-8, Budget(rel=9.5))],
)
def test_power_edges_within_budget_and_stream_once(exponent, budget, tmp_path):
    def power(x):
        return x**exponent

    # Squaring three times amplifies the roundings by 4 + 2 + 1; inversion adds the reciprocal's 2.5 u.
    octaves = (-7, 7) if abs(exponent) == 8 else (-62, 64)
    x = float18_octaves(*octaves, signed=True)
    if exponent >= 0:
        x = np.concatenate([x, np.zeros(256, np.float32)])
    program = axelera(power)
    compiled = program.compile(x, output_folder=str(tmp_path))
    actual = compiled(x)
    assert_within("power", actual, x.astype(np.float64) ** exponent, budget, x)
    assert_streaming_traffic(compiled.lib_path, x.nbytes + actual.nbytes)


def test_power_beyond_supported_limit_is_rejected():
    def power(x):
        return x**9

    with pytest.raises(RuntimeError, match="pow.*on the DPU.*not supported"):
        axelera(power).compile(np.ones(512, np.float32))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def test_sigmoid_is_zero_where_its_exponential_overflows():
    # e^-x exceeds the largest float18, 2^64, for x below -44.4: its reciprocal is 0, as for 1/inf.
    x = np.linspace(-100.0, 10.0, 512, dtype=np.float32)
    actual = axelera(_sigmoid)(x)
    assert np.all(np.isfinite(actual))
    assert np.all(actual[x < -45.0] == 0.0)
    np.testing.assert_allclose(actual, _sigmoid(x.astype(np.float64)), atol=1e-3)

"""Binary operations over the float18 range, within budgets of float18 unit roundoffs (u = 2^-11).

The operands are exact float18s of every octave whose results stay float18s: paired at random, and, for addition and
subtraction, within the same octave as well, where subtraction cancels. Addition, subtraction and multiplication round
once (1 u), as the card does correctly; a difference within an octave is exact (Sterbenz). Division multiplies by
the reciprocal, which Metis's lookup tables compute to 2.5 u (3.5 u). maximum and minimum are exact; hypot squares,
adds and takes the square root (3.5 u).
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
    round_float18,
)


def _add(a, b):
    return a + b


def _sub(a, b):
    return a - b


def _mul(a, b):
    return a * b


def _div(a, b):
    return a / b


def _maximum(a, b):
    return np.maximum(a, b)


def _minimum(a, b):
    return np.minimum(a, b)


def _hypot(a, b):
    return np.hypot(a, b)


# Each operation: its function, its float64 reference, the octaves of its operands and its budget. Sums of operands
# from 2^-50 on are multiples of 2^-60, so that they are 0 or float18s; products and quotients of operands within
# 2^±31 or 2^±30 are float18s, and so are the squares hypot sums. The squares and their sum round once each (2 u of the
# sum), which the square root halves before adding its own 2.5 u.
_BINARY = {
    "add": (_add, np.add, (-50, 63), Budget(rel=1)),
    "sub": (_sub, np.subtract, (-50, 63), Budget(rel=1)),
    "mul": (_mul, np.multiply, (-31, 31), Budget(rel=1)),
    "div": (_div, np.divide, (-30, 31), Budget(rel=3.5)),
    "maximum": (_maximum, np.maximum, (-62, 64), EXACT),
    "minimum": (_minimum, np.minimum, (-62, 64), EXACT),
    "hypot": (_hypot, np.hypot, (-31, 31), Budget(rel=3.5)),
}


def _operands(octaves, pairing):
    a = float18_octaves(*octaves, signed=True, seed=0)
    b = float18_octaves(*octaves, signed=True, seed=1)
    if pairing == "any_octave":
        b = np.random.default_rng(2).permutation(b)
    return a, b


@pytest.mark.parametrize(
    ("op", "pairing"),
    [(op, "any_octave") for op in sorted(_BINARY)]
    + [("add", "same_octave"), ("sub", "same_octave")],
)
def test_binary_op_within_budget(op, pairing):
    fn, reference, octaves, budget = _BINARY[op]
    if (op, pairing) == ("sub", "same_octave"):
        budget = EXACT
    a, b = _operands(octaves, pairing)
    assert_within(
        op,
        axelera(fn)(a, b),
        reference(a.astype(np.float64), b.astype(np.float64)),
        budget,
        a,
        b,
    )


def _multiply_add(a, b, out):
    for i in range(a.shape[0]):
        out[i] = a[i] * b[i] + a[i]


@pytest.mark.parametrize("fuse", [None, False, True], ids=["default", "mul_add", "fma"])
def test_multiply_add_rounds_twice_and_streams_once(fuse):
    # Reusing a as the addend needs only two input streams. Near b = -1, cancellation exposes product rounding.
    step = 2.0**-10
    a = np.concatenate(
        [np.full(128, 1.0 + step, np.float32), float18_octaves(-20, 21, signed=True)]
    )
    b = np.resize(
        np.array(
            [-1.0 + step, -1.0 - step, -0.5, 0.5, 1.5, 2.0, -1.0, 0.0], np.float32
        ),
        a.shape,
    )
    product = a.astype(np.float64) * b.astype(np.float64)
    expected = round_float18(round_float18(product).astype(np.float64) + a)
    fused = round_float18(product + a)
    assert np.any(expected != fused), "operands must distinguish one rounding from two"
    out = np.empty_like(a)
    program = axelera(_multiply_add)
    program.options.fuse_fma = fuse
    if fuse:
        # The DPU rounds the product, so it cannot compute a fused multiply-add.
        with pytest.raises(Exception, match="fused multiply-add, which rounds once"):
            program.compile(a, b, out)
        return
    compiled = program.compile(a, b, out)
    compiled(a, b, out)
    np.testing.assert_array_equal(out, expected)
    assert_streaming_traffic(compiled.lib_path, a.nbytes + b.nbytes + out.nbytes)


@pytest.mark.parametrize("n", [2, 100])
def test_elementwise_ending_in_a_partial_pword(n):
    # The last PWORD is stored whole, its padding past the end of the result.
    a, b = (
        np.random.default_rng(n + k).integers(-64, 64, n).astype(np.float32)
        for k in range(2)
    )
    np.testing.assert_array_equal(axelera(_add)(a, b), a + b)

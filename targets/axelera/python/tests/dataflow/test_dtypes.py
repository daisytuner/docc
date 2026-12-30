"""Programs of low-precision floats on the device, which stores float32 and float18 only: the SDFG keeps the
arguments' types until expansion widens them to Float (passes::FloatWidening), and callers get their own types back.
Contractions still slice each operand by its own precision: two slices for 16-bit floats, as for float32, and one for
FP8, whose 4 or 3 significant bits one int8 slice covers.
"""

import ml_dtypes
import numpy as np
import pytest
from axelera_testing import FLOAT18_EPS, MATMUL_ROUNDINGS, axelera, mvm_matmuls, uniform

# Significand bits of each type.
DTYPES = {
    "float16": (np.float16, 11),
    "bfloat16": (ml_dtypes.bfloat16, 8),
    "float8_e4m3fn": (ml_dtypes.float8_e4m3fn, 4),
    "float8_e5m2": (ml_dtypes.float8_e5m2, 3),
}


def _product(a, b):
    return a * b


def _scale_into(a, b):
    b[:] = a * 2.0


def _matmul(a, b):
    return a @ b


class TestElementwise:
    @pytest.mark.parametrize("name", DTYPES)
    def test_product(self, name):
        """The device rounds to float18, the host to the type: within a unit in the last place of NumPy's result."""
        dtype, significand = DTYPES[name]
        a = uniform(64, 128, low=0.5, high=2.0, seed=0).astype(dtype)
        b = uniform(64, 128, low=0.5, high=2.0, seed=1).astype(dtype)
        actual = axelera(_product)(a, b)
        assert actual.dtype == dtype
        expected = (a * b).astype(np.float64)
        error = np.abs(actual.astype(np.float64) - expected) / np.abs(expected)
        assert error.max() <= 2.0 ** (1 - significand)


class TestInPlace:
    @pytest.mark.parametrize("name", ["float16", "bfloat16"])
    def test_scale(self, name):
        dtype, _ = DTYPES[name]
        a = uniform(64, 128, low=-1.0, seed=0).astype(dtype)
        b = np.zeros_like(a)
        axelera(_scale_into)(a, b)
        assert b.dtype == dtype
        np.testing.assert_array_equal(b, (a * 2.0).astype(dtype))


class TestMatmul:
    @pytest.mark.parametrize(
        "name, matmuls",
        [
            ("float32", 3),
            ("float16", 3),
            ("bfloat16", 3),
            ("float8_e4m3fn", 1),
            ("float8_e5m2", 1),
        ],
    )
    def test_slices(self, name, matmuls):
        """NumPy's result type (float16 for float16, float32 for ml_dtypes' types), within float18's precision or the
        operands' own unit roundoff relative to the magnitudes summed."""
        dtype, significand = DTYPES.get(name, (np.float32, 24))
        a = uniform(64, 128, low=-1.0, seed=0).astype(dtype)
        b = uniform(128, 64, low=-1.0, seed=1).astype(dtype)
        program = axelera(_matmul)
        actual = program(a, b)
        assert actual.dtype == (a @ b).dtype
        exact_a, exact_b = a.astype(np.float64), b.astype(np.float64)
        error = np.max(
            np.abs(actual.astype(np.float64) - exact_a @ exact_b)
            / (np.abs(exact_a) @ np.abs(exact_b))
        )
        assert error <= max(MATMUL_ROUNDINGS * FLOAT18_EPS, 2.0**-significand)
        json = program.last_sdfg.to_json()
        assert mvm_matmuls(json) == matmuls

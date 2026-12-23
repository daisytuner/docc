"""The DPU's float18 arithmetic, bit for bit: every value cast to float18 and every result in a DPU register rounds to
nearest even (see axelera_testing.round_float18)."""

import numpy as np
from axelera_testing import axelera, round_float18, uniform


def _copy(a):
    return a + 0.0


def _scale_add(a, b):
    return 2.0 * a + b


def _assert_bits_equal(actual, expected):
    actual, expected = np.asarray(actual, np.float32), np.asarray(expected, np.float32)
    differ = int((actual.view(np.uint32) != expected.view(np.uint32)).sum())
    assert differ == 0, f"{differ} of {actual.size} elements differ in their bits"


def test_streaming_rounds_to_float18():
    a = uniform(4096, low=-1.0)
    _assert_bits_equal(axelera(_copy)(a), round_float18(a))


def test_each_operation_rounds_to_float18():
    a, b = uniform(4096, low=-1.0), uniform(4096, low=-1.0, seed=1)
    expected = round_float18(round_float18(2.0 * round_float18(a)) + round_float18(b))
    _assert_bits_equal(axelera(_scale_add)(a, b), expected)

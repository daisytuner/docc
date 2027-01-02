"""Reductions over 65536 elements, which docc splits into chunks over all cores and combines on one.

- max and min are exact.
- Sums of integers are exact as long as every partial sum is a float18, below 2^11, in whichever order the cores sum
  them: so a value lost, read twice or read before it is written changes the result, whatever the schedule.
- Other sums err by up to d * u * sum(|a|), for the d float18 roundings of the longest path through the schedule:
  each lane sums a chunk of 64 PWORDs (63), then the 16 chunks' partials (15), then the add_reduce tree of the 64 lanes
  (6); u = 2^-11. On random operands the error stays far smaller, about one rounding of the result.
"""

import numpy as np
import pytest
from axelera_testing import FLOAT18_EPS, axelera, float18_octaves, round_float18

N = 65536
SUM_DEPTH = 63 + 15 + 6


def _sum(a):
    return np.sum(a)


def _max(a):
    return np.max(a)


def _min(a):
    return np.min(a)


@pytest.mark.parametrize(
    ("fn", "reference"), [(_max, np.max), (_min, np.min)], ids=["max", "min"]
)
def test_extremum_is_exact(fn, reference):
    a = np.random.default_rng(0).permutation(
        float18_octaves(-62, 64, signed=True, per_octave=264)
    )[:N]
    assert axelera(fn)(a) == reference(a)


def test_sum_of_integers_is_exact():
    a = np.zeros(N, np.float32)
    a[np.random.default_rng(0).choice(N, 2048, replace=False)] = 1.0
    assert axelera(_sum)(a) == 2048.0


def test_sum_within_the_depth_of_its_schedule():
    a = np.random.default_rng(1).permutation(
        float18_octaves(-12, 4, signed=True, per_octave=2048)
    )[:N]
    exact = np.sum(a.astype(np.float64))
    error = abs(float(axelera(_sum)(a)) - exact)
    allowed = SUM_DEPTH * FLOAT18_EPS * np.sum(np.abs(a.astype(np.float64)))
    assert error <= allowed, f"errs by {error:.3g}, allowed {allowed:.3g}"


def _shifted_sum(a):
    return np.sum(a + 1.0)


def _shifted_max(a):
    return np.max(a - 10.0)


def _shifted_min(a):
    return np.min(a + 10.0)


# A reduction over elements that are not whole PWORDs runs its last PWORD whole, its lanes past the end masked to the
# identity. Without the mask the padding, a shifted zero, would add 1 per lane, or win the max of negative values and
# the min of positive ones.
@pytest.mark.parametrize("n", [2, 70, 100])
@pytest.mark.parametrize(
    ("fn", "reference"),
    [
        (_shifted_sum, lambda a: np.sum(a + 1.0)),
        (_shifted_max, lambda a: np.max(a - 10.0)),
        (_shifted_min, lambda a: np.min(a + 10.0)),
    ],
    ids=["sum", "max", "min"],
)
def test_reduction_ending_in_a_partial_pword_is_exact(fn, reference, n):
    a = np.random.default_rng(n).integers(-4, 4, n).astype(np.float32)
    assert axelera(fn)(a) == reference(a)


def _row_max(a, out):
    out[:] = np.max(a, axis=-1, keepdims=True)


def test_results_per_row_reach_the_caller_one_per_row():
    # Each row's reduction stores its result as a PWORD of its own, which the host reads one per row.
    a = np.random.default_rng(0).standard_normal((4, 64)).astype(np.float32)
    out = np.zeros((4, 1), np.float32)
    axelera(_row_max)(a, out)
    np.testing.assert_array_equal(out, round_float18(a).max(axis=-1, keepdims=True))


def _rms_norm(x, w):
    return x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6) * w


def _layer_norm(x, w):
    mean = np.mean(x, axis=1, keepdims=True)
    centered = x - mean
    return (
        centered
        / np.sqrt(np.mean(centered * centered, axis=1, keepdims=True) + 1e-6)
        * w
    )


@pytest.mark.parametrize("fn", [_rms_norm, _layer_norm], ids=["rms_norm", "layer_norm"])
def test_rows_read_a_result_per_row_through_elementwise_steps(fn):
    # sqrt(mean + eps) and a mean bound to a variable are one value per row, though the frontend hands eps to the
    # addition as a scalar and binds the variable through a copy: the rows read them as results per row rather than as
    # a matrix the transposer would broadcast.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((128, 1024)).astype(np.float32)
    w = rng.standard_normal(1024).astype(np.float32)
    expected = fn(x.astype(np.float64), w.astype(np.float64))
    error = np.abs(axelera(fn)(x, w) - expected).max() / np.abs(expected).max()
    assert error <= 4 * FLOAT18_EPS

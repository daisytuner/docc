import numpy as np
import pytest
from axelera_testing import (
    Budget,
    assert_within,
    axelera,
    float18_octaves,
    not_yet,
    uniform,
)


def _sin(x):
    return np.sin(x)


def _cos(x):
    return np.cos(x)


def _tan(x):
    return np.tan(x)


def _tanh(x):
    return np.tanh(x)


def _sinh(x):
    return np.sinh(x)


def _cosh(x):
    return np.cosh(x)


def _exp_range():
    """Where e^x and e^-x are float18s, as for exp in test_unary.py."""
    return float18_octaves(-62, 6, signed=True, where=lambda x: np.abs(x) <= 42)


# Each function: its float64 reference, its operands, and its budget in float18 unit roundoffs, None until measured on a
# card. tanh is 1 - 2 / (e^2x + 1), which errs absolutely: by 1 u from the last rounding, 2 * (2.5 + 1) from the
# reciprocal and the addition, and up to 1.65 from e^2x, damped by sech^2(x); measured, up to 3.8 u. So it loses
# arguments below 2^-12, which round to 0, and saturates exactly from 9 on, where the DPU's clamp must preserve it.
_FUNCTIONS = {
    "sin": (_sin, np.sin, lambda: uniform(512, low=-1.0, high=1.0), None),
    "cos": (_cos, np.cos, lambda: uniform(512, low=-1.0, high=1.0), None),
    # Clear of the poles at +-pi/2.
    "tan": (_tan, np.tan, lambda: uniform(512, low=-1.0, high=1.0), None),
    "tanh": (
        _tanh,
        np.tanh,
        lambda: float18_octaves(-62, 64, signed=True),
        Budget(rel=1, abs=9),
    ),
    # (e^x -+ e^-x) / 2: e^x errs by exp's (2.5 + 1.5 |x|) u, e^-x by the reciprocal's 2.5 u more, both relative to
    # cosh(x), and the difference or sum rounds once. So sinh errs absolutely where it cancels, near 0, and grows with
    # |x| as exp does.
    "sinh": (_sinh, np.sinh, _exp_range, Budget(rel=6, abs=6.5, per_x=3)),
    "cosh": (_cosh, np.cosh, _exp_range, Budget(rel=6, per_x=1.5)),
}


# Metis's DPU computes sin and cos with no lookup tables yet, nor tan, their quotient; tanh is exp2 and recip, which
# it computes with tables.
_METIS_LACKS = {"sin", "cos", "tan"}


def _on(function):
    marks = []
    if function in _METIS_LACKS:
        marks.append(
            not_yet(
                "Metis's DPU has no sin and cos, and no lookup tables compute them yet (docc-axelera's OPEN_ISSUES #7)",
                raises=RuntimeError,
            )
        )
    return pytest.param(function, marks=marks, id=function)


@pytest.mark.parametrize("function", [_on(function) for function in sorted(_FUNCTIONS)])
def test_trigonometric_function_within_budget(function):
    fn, reference, operands, budget = _FUNCTIONS[function]
    x = operands()
    actual = axelera(fn)(x)
    if budget is None:
        pytest.fail(f"{function} runs, but has no budget measured on a card yet")
    assert_within(function, actual, reference(x.astype(np.float64)), budget, x)

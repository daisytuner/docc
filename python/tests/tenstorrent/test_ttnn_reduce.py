"""Dispatcher tests of the Tenstorrent target for the reduction library nodes."""

import ml_dtypes
import numpy as np
import pytest

from docc.sdfg import StructuredSDFGBuilder

from _tt_utils import (
    add_arguments,
    assert_close,
    assert_tiled_transfers,
    compile_for_tt,
    expand,
    requires_tt,
    tensor,
)


def softmax(x, axis):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


REFERENCES = {
    "sum": lambda x, axes, keepdims: np.sum(x, axis=axes, keepdims=keepdims),
    "mean": lambda x, axes, keepdims: np.mean(x, axis=axes, keepdims=keepdims),
    "max": lambda x, axes, keepdims: np.max(x, axis=axes, keepdims=keepdims),
    "min": lambda x, axes, keepdims: np.min(x, axis=axes, keepdims=keepdims),
    # docc's StdNode is the population standard deviation
    "std": lambda x, axes, keepdims: np.std(x, axis=axes, keepdims=keepdims),
    "softmax": lambda x, axes, keepdims: softmax(x, axes[0]),
}

OPS = sorted(REFERENCES)

# (shape, axes, keepdims)
CASES = [
    ((64, 128), [1], False),
    ((64, 128), [0], False),
    ((64, 128), [-1], True),
    ((8, 32, 64), [2], False),
    ((8, 32, 64), [1], True),
    ((5, 50), [1], False),
]

# Each device test takes seconds on the simulator: every op runs once, the cases and dtypes are swept on a few ops
SWEPT_OPS = ["sum", "softmax"]
DEVICE_CASES = [(op, CASES[0], np.float32) for op in OPS] + [
    (op, case, dtype)
    for op in SWEPT_OPS
    for case in CASES
    for dtype in (np.float32, ml_dtypes.bfloat16)
    if (case, dtype) != (CASES[0], np.float32)
    # Softmax keeps the shape; its node rejects keepdims
    and not (op == "softmax" and case[2])
]

# Softmax keeps the shape and is over one axis only
MULTI_AXIS_CASES = [
    ((8, 32, 64), [1, 2], False),
    ((8, 32, 64), [0, 2], True),
]


def output_shape(op, shape, axes, keepdims):
    if op == "softmax":
        return shape
    axes = {a % len(shape) for a in axes}
    if keepdims:
        return tuple(1 if i in axes else d for i, d in enumerate(shape))
    return tuple(d for i, d in enumerate(shape) if i not in axes)


def build(op, shape, axes, keepdims, dtype):
    builder = StructuredSDFGBuilder(f"reduce_{op}")
    add_arguments(builder, dtype, "X", "Y")
    builder.add_reduce_op(
        op,
        "X",
        tensor(dtype, shape),
        "Y",
        tensor(dtype, output_shape(op, shape, axes, keepdims)),
        axes,
        keepdims,
    )
    return builder.move()


def case_id(case):
    shape, axes, keepdims = case
    return (
        "x".join(map(str, shape))
        + "-axes"
        + "_".join(map(str, axes))
        + ("-keepdims" if keepdims else "")
    )


@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
@pytest.mark.parametrize("op", OPS)
def test_is_mapped(op, dtype):
    sdfg = build(op, (64, 128), [1], False, dtype)
    assert expand(sdfg) == 1
    assert_tiled_transfers(sdfg, 1)


@pytest.mark.parametrize("op", ["sum", "mean", "max", "min", "std"])
@pytest.mark.parametrize("case", MULTI_AXIS_CASES, ids=case_id)
def test_multiple_axes_are_mapped(op, case):
    shape, axes, keepdims = case
    assert expand(build(op, shape, axes, keepdims, np.float32)) == 1


def test_softmax_over_several_axes_is_not_mapped():
    assert expand(build("softmax", (8, 32, 64), [1, 2], False, np.float32)) == 0


@pytest.mark.parametrize("op", ["sum", "softmax"])
def test_double_is_not_mapped(op):
    assert expand(build(op, (64, 128), [1], False, np.float64)) == 0


def test_strided_input_is_not_mapped():
    builder = StructuredSDFGBuilder("reduce_strided")
    add_arguments(builder, np.float32, "X", "Y")
    # Every second row of a 128x128 matrix
    strided = tensor(np.float32, (64, 128), strides=(256, 1))
    builder.add_reduce_op(
        "sum", "X", strided, "Y", tensor(np.float32, (64,)), [1], False
    )
    assert expand(builder.move()) == 0


def run(op, shape, axes, keepdims, dtype, tmp_path):
    sdfg = build(op, shape, axes, keepdims, dtype)
    assert expand(sdfg) == 1
    compiled = compile_for_tt(sdfg, tmp_path)

    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
    y = np.zeros(output_shape(op, shape, axes, keepdims), dtype=dtype)
    compiled(x, y)

    expected = REFERENCES[op](x.astype(np.float32), tuple(axes), keepdims)
    assert_close(y, np.reshape(expected, y.shape), dtype)


@pytest.mark.tenstorrent()
@requires_tt
@pytest.mark.parametrize(
    "device_case",
    DEVICE_CASES,
    ids=lambda c: f"{c[0]}-{case_id(c[1])}-{np.dtype(c[2]).name}",
)
def test_on_device(device_case, tmp_path):
    op, (shape, axes, keepdims), dtype = device_case
    run(op, shape, axes, keepdims, dtype, tmp_path)


@pytest.mark.tenstorrent()
@requires_tt
@pytest.mark.parametrize("case", MULTI_AXIS_CASES, ids=case_id)
@pytest.mark.parametrize("op", ["sum", "std"])
def test_multiple_axes_on_device(op, case, tmp_path):
    shape, axes, keepdims = case
    run(op, shape, axes, keepdims, np.float32, tmp_path)

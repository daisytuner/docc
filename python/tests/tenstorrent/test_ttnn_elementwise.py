"""Dispatcher tests of the Tenstorrent target for the elementwise library nodes."""

import math

import ml_dtypes
import numpy as np
import pytest

from docc.sdfg import Pointer, StructuredSDFGBuilder, TargetOptions

from _tt_utils import (
    add_arguments,
    assert_close,
    assert_tiled_transfers,
    compile_for_tt,
    expand,
    requires_tt,
    scalar,
    tensor,
    transfer_nodes,
)

erf = np.vectorize(math.erf, otypes=[np.float32])


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def signed(rng, shape):
    return rng.uniform(-2.0, 2.0, shape)


def positive(rng, shape):
    return rng.uniform(0.5, 2.0, shape)


def with_zeros(rng, shape):
    return rng.choice([0.0, 1.0, -1.5], shape)


# builder op name: (numpy reference, generators of the inputs)
BINARY = {
    "add": (np.add, signed, signed),
    "sub": (np.subtract, signed, signed),
    "mul": (np.multiply, signed, signed),
    "div": (np.divide, signed, positive),
    "pow": (np.power, positive, signed),
    "max": (np.maximum, signed, signed),
    "min": (np.minimum, signed, signed),
}

UNARY = {
    "abs": (np.abs, signed),
    "sqrt": (np.sqrt, positive),
    "tanh": (np.tanh, signed),
    "exp": (np.exp, signed),
    "sigmoid": (sigmoid, signed),
    "logical_not": (lambda x: (x == 0).astype(np.float32), with_zeros),
    "rsqrt": (lambda x: 1.0 / np.sqrt(x), positive),
}

# Nodes with an own builder method
ACTIVATIONS = {
    "relu": (lambda b, *args: b.add_relu(*args), lambda x: np.maximum(x, 0)),
    "gelu": (lambda b, *args: b.add_gelu(*args, tanh_approx=False), gelu),
    "gelu_tanh": (lambda b, *args: b.add_gelu(*args, tanh_approx=True), gelu_tanh),
    "erf": (lambda b, *args: b.add_erf(*args), erf),
}

OPS = sorted(BINARY) + sorted(UNARY) + sorted(ACTIVATIONS)

SHAPES = [(64, 128), (2, 32, 64), (3, 50)]

# Each device test takes seconds on the simulator: every op runs once, the shapes and dtypes are swept on a few ops
SWEPT_OPS = ["add", "exp", "gelu"]
DEVICE_CASES = [(op, SHAPES[0], np.float32) for op in OPS] + [
    (op, shape, dtype)
    for op in SWEPT_OPS
    for shape in SHAPES
    for dtype in (np.float32, ml_dtypes.bfloat16)
    if (shape, dtype) != (SHAPES[0], np.float32)
]


def device_case_id(case):
    op, shape, dtype = case
    return f"{op}-{'x'.join(map(str, shape))}-{np.dtype(dtype).name}"


def build(op, shape, dtype):
    """An SDFG computing C = op(A[, B]) on argument pointers A, (B,) C."""
    builder = StructuredSDFGBuilder(f"ew_{op}")
    t = tensor(dtype, shape)
    if op in BINARY:
        add_arguments(builder, dtype, "A", "B", "C")
        builder.add_elementwise_op(op, "A", t, "B", t, "C", t)
    elif op in UNARY:
        add_arguments(builder, dtype, "A", "C")
        builder.add_elementwise_unary_op(op, "A", t, "C", t)
    else:
        add_arguments(builder, dtype, "A", "C")
        ACTIVATIONS[op][0](builder, "A", t, "C", t)
    return builder.move()


def inputs(op, shape, dtype, rng):
    if op in BINARY:
        generators = BINARY[op][1:]
    elif op in UNARY:
        generators = UNARY[op][1:]
    else:
        generators = (signed,)
    return [g(rng, shape).astype(dtype) for g in generators]


def reference(op, *args):
    args = [a.astype(np.float32) for a in args]
    if op in BINARY:
        return BINARY[op][0](*args)
    if op in UNARY:
        return UNARY[op][0](*args)
    return ACTIVATIONS[op][1](*args)


@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
@pytest.mark.parametrize("op", OPS)
def test_is_mapped(op, dtype):
    sdfg = build(op, (64, 128), dtype)
    assert expand(sdfg) == 1
    assert_tiled_transfers(sdfg, 2 if op in BINARY else 1)


@pytest.mark.parametrize("reshaped", [False, True])
def test_intermediate_transfer_elimination(reshaped):
    builder = StructuredSDFGBuilder("ew_intermediate")
    add_arguments(builder, np.float32, "A", "B", "C")
    builder.add_container("T", Pointer(scalar(np.float32)))
    builder.add_malloc_block("T", str(64 * 128 * 4))
    t = tensor(np.float32, (64, 128))
    view = tensor(np.float32, (128, 64)) if reshaped else t
    builder.add_elementwise_op("mul", "A", t, "B", t, "T", t)
    builder.add_elementwise_unary_op("exp", "T", view, "C", view)
    builder.add_free_block("T")
    sdfg = builder.move()
    assert expand(sdfg) == 2
    sdfg.simplify()
    sdfg.schedule(TargetOptions("tenstorrent", "server"))
    sdfg.validate()
    directions = [n["transfer_direction"] for n in transfer_nodes(sdfg)]
    # A flat host view can change shape, a tiled device tensor cannot.
    assert directions.count(1) == (3 if reshaped else 2)
    assert directions.count(-1) == (2 if reshaped else 1)


@pytest.mark.parametrize("op", ["add", "exp", "relu"])
def test_double_is_not_mapped(op):
    sdfg = build(op, (64, 128), np.float64)
    assert expand(sdfg) == 0


def test_broadcast_operand_is_not_mapped():
    builder = StructuredSDFGBuilder("ew_broadcast")
    add_arguments(builder, np.float32, "A", "B", "C")
    full = tensor(np.float32, (64, 128))
    # B is a row broadcast over the 64 rows
    row = tensor(np.float32, (64, 128), strides=(0, 1))
    builder.add_elementwise_op("add", "A", full, "B", row, "C", full)
    assert expand(builder.move()) == 0


def test_strided_operand_is_not_mapped():
    builder = StructuredSDFGBuilder("ew_strided")
    add_arguments(builder, np.float32, "A", "C")
    # Every second column of a 64x256 matrix
    strided = tensor(np.float32, (64, 128), strides=(256, 2))
    builder.add_elementwise_unary_op(
        "exp", "A", strided, "C", tensor(np.float32, (64, 128))
    )
    assert expand(builder.move()) == 0


@pytest.mark.tenstorrent()
@requires_tt
@pytest.mark.parametrize("case", DEVICE_CASES, ids=device_case_id)
def test_on_device(case, tmp_path):
    op, shape, dtype = case
    sdfg = build(op, shape, dtype)
    assert expand(sdfg) == 1
    compiled = compile_for_tt(sdfg, tmp_path)

    rng = np.random.default_rng(0)
    args = inputs(op, shape, dtype, rng)
    out = np.zeros(shape, dtype=dtype)
    compiled(*args, out)

    assert_close(out, reference(op, *args), dtype)


@pytest.mark.tenstorrent()
@requires_tt
def test_two_nodes_in_one_sdfg(tmp_path):
    """Both nodes' code shares the runtime and device of one generated file."""
    builder = StructuredSDFGBuilder("ew_chain")
    add_arguments(builder, np.float32, "A", "B", "T", "C")
    t = tensor(np.float32, (64, 128))
    builder.add_elementwise_op("mul", "A", t, "B", t, "T", t)
    builder.add_elementwise_unary_op("exp", "T", t, "C", t)
    sdfg = builder.move()
    assert expand(sdfg) == 2
    compiled = compile_for_tt(sdfg, tmp_path)

    rng = np.random.default_rng(0)
    a, b = (signed(rng, (64, 128)).astype(np.float32) for _ in range(2))
    tmp, out = np.zeros_like(a), np.zeros_like(a)
    compiled(a, b, tmp, out)

    assert_close(tmp, a * b, np.float32)
    assert_close(out, np.exp(a * b), np.float32)

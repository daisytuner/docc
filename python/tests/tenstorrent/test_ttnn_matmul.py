"""Dispatcher tests of the Tenstorrent target for the MatMul library node."""

import ml_dtypes
import numpy as np
import pytest

from docc.sdfg import Pointer, StructuredSDFGBuilder

from _tt_utils import (
    add_arguments,
    assert_close,
    assert_tiled_transfers,
    compile_for_tt,
    expand,
    mapped_operations,
    requires_tt,
    scalar,
    tensor,
    transfer_nodes,
)


def transposed(dtype, rows, cols, batch=()):
    """A rows x cols (batched) matrix stored as its transpose, i.e. column-major."""
    strides = [
        rows * cols * int(np.prod(batch[i + 1 :], dtype=int)) for i in range(len(batch))
    ]
    return tensor(dtype, (*batch, rows, cols), strides=(*strides, 1, rows))


# name: (A shape, B shape, A transposed in memory, B transposed in memory)
MATMULS = {
    "matrices": ((64, 96), (96, 128), False, False),
    "odd": ((33, 47), (47, 65), False, False),
    "transposed_a": ((64, 96), (96, 128), True, False),
    "transposed_b": ((64, 96), (96, 128), False, True),
    "transposed_both": ((64, 96), (96, 128), True, True),
    "batched": ((4, 64, 96), (4, 96, 128), False, False),
    "batched_times_matrix": ((2, 4, 64, 96), (96, 128), False, False),
}


def matmul_type(dtype, shape, is_transposed):
    if is_transposed:
        return transposed(dtype, shape[-2], shape[-1], shape[:-2])
    return tensor(dtype, shape)


def build_matmul(case, dtype):
    a_shape, b_shape, ta, tb = MATMULS[case]
    builder = StructuredSDFGBuilder(f"matmul_{case}")
    add_arguments(builder, dtype, "A", "B", "Y")
    y_shape = np.broadcast_shapes(a_shape[:-2], b_shape[:-2]) + (
        a_shape[-2],
        b_shape[-1],
    )
    builder.add_matmul_op(
        "A",
        matmul_type(dtype, a_shape, ta),
        "B",
        matmul_type(dtype, b_shape, tb),
        "Y",
        tensor(dtype, y_shape),
    )
    return builder.move(), y_shape


def operand(rng, shape, is_transposed, dtype):
    """A random operand of `shape` and the buffer it is stored in."""
    if not is_transposed:
        value = rng.uniform(-1.0, 1.0, shape).astype(dtype)
        return value, value
    stored = rng.uniform(-1.0, 1.0, (*shape[:-2], shape[-1], shape[-2])).astype(dtype)
    return np.swapaxes(stored, -1, -2), np.ascontiguousarray(stored)


@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
@pytest.mark.parametrize("case", sorted(MATMULS))
def test_matmul_is_mapped(case, dtype):
    sdfg, _ = build_matmul(case, dtype)
    assert expand(sdfg) == 1
    assert_tiled_transfers(sdfg, 2)


def test_matmul_matrix_times_batched_is_not_mapped():
    builder = StructuredSDFGBuilder("matmul_matrix_batched")
    add_arguments(builder, np.float32, "A", "B", "Y")
    builder.add_matmul_op(
        "A",
        tensor(np.float32, (64, 96)),
        "B",
        tensor(np.float32, (4, 96, 128)),
        "Y",
        tensor(np.float32, (4, 64, 128)),
    )
    assert expand(builder.move()) == 0


def test_matmul_double_is_not_mapped():
    sdfg, _ = build_matmul("matrices", np.float64)
    assert expand(sdfg) == 0


@pytest.mark.tenstorrent()
@requires_tt
@pytest.mark.parametrize(
    "case, dtype",
    [(case, np.float32) for case in sorted(MATMULS)]
    + [("matrices", ml_dtypes.bfloat16), ("batched", ml_dtypes.bfloat16)],
)
def test_matmul_on_device(case, dtype, tmp_path):
    a_shape, b_shape, ta, tb = MATMULS[case]
    sdfg, y_shape = build_matmul(case, dtype)
    assert expand(sdfg) == 1
    compiled = compile_for_tt(sdfg, tmp_path)

    rng = np.random.default_rng(0)
    a, a_buffer = operand(rng, a_shape, ta, dtype)
    b, b_buffer = operand(rng, b_shape, tb, dtype)
    y = np.zeros(y_shape, dtype=dtype)
    compiled(a_buffer, b_buffer, y)

    assert_close(y, np.matmul(a.astype(np.float32), b.astype(np.float32)), dtype)


def test_gemm_uses_metalium_with_tiled_transfers():
    """BLAS GEMM stays with the target's Metalium kernels."""
    builder = StructuredSDFGBuilder("gemm_plain")
    add_arguments(builder, np.float32, "A", "B", "C")
    builder.add_gemm("A", "B", "C", "1.0", "0.0", "64", "128", "96", False, False)
    sdfg = builder.move()
    assert expand(sdfg) == 0
    assert mapped_operations(sdfg) == {("GEMM", "TENSTORRENT_WithoutTransfers"): 1}
    assert_tiled_transfers(sdfg, 2)


@pytest.mark.tenstorrent()
@requires_tt
def test_matmul_relu_stays_on_device(tmp_path):
    builder = StructuredSDFGBuilder("matmul_relu")
    add_arguments(builder, np.float32, "A", "B", "Y")
    builder.add_container("T", Pointer(scalar(np.float32)))
    builder.add_malloc_block("T", str(64 * 128 * 4))
    out_type = tensor(np.float32, (64, 128))
    builder.add_matmul_op(
        "A",
        tensor(np.float32, (64, 96)),
        "B",
        tensor(np.float32, (96, 128)),
        "T",
        out_type,
    )
    builder.add_relu("T", out_type, "Y", out_type)
    builder.add_free_block("T")
    sdfg = builder.move()
    assert expand(sdfg) == 2
    compiled = compile_for_tt(sdfg, tmp_path)
    directions = [n["transfer_direction"] for n in transfer_nodes(sdfg)]
    assert directions.count(1) == 2
    assert directions.count(-1) == 1

    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (64, 96)).astype(np.float32)
    b = rng.uniform(-1, 1, (96, 128)).astype(np.float32)
    y = np.zeros((64, 128), dtype=np.float32)
    compiled(a, b, y)
    assert_close(y, np.maximum(a @ b, 0), np.float32)


@pytest.mark.tenstorrent()
@requires_tt
def test_metalium_gemm_matches_ttnn_fp32_fidelity(tmp_path):
    """Match TT-NN's Wormhole HiFi3 workaround and Blackhole HiFi4 default."""
    builder = StructuredSDFGBuilder("gemm_fidelity")
    add_arguments(builder, np.float32, "A", "B", "Y")
    builder.add_gemm("A", "B", "Y", "1.0", "0.0", "64", "128", "96", False, False)
    gemm = builder.move()
    assert expand(gemm) == 0
    assert mapped_operations(gemm) == {("GEMM", "TENSTORRENT_WithoutTransfers"): 1}
    metalium = compile_for_tt(gemm, tmp_path / "metalium")

    matmul, shape = build_matmul("matrices", np.float32)
    assert expand(matmul) == 1
    ttnn = compile_for_tt(matmul, tmp_path / "ttnn")

    # One nonzero product per output removes differences in reduction order.
    # Vary low mantissa bits so omitting the fourth multiply phase is observable.
    a = np.zeros((64, 96), dtype=np.float32)
    b = np.zeros((96, 128), dtype=np.float32)
    a[:, 0] = 1 + np.arange(64) / 1024
    b[0, :] = 1 + np.arange(128) / 1024
    actual = np.empty(shape, dtype=np.float32)
    expected = np.empty_like(actual)
    metalium(a, b, actual)
    ttnn(a, b, expected)
    assert_close(expected, a @ b, np.float32)
    np.testing.assert_array_equal(actual, expected)

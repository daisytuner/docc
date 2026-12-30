"""Transfer elimination between Metalium GEMM and TT-NN tensor operations."""

import numpy as np
import pytest

from docc.sdfg import Pointer, StructuredSDFGBuilder, TargetOptions

from _tt_utils import (
    add_arguments,
    assert_close,
    compile_for_tt,
    expand,
    library_nodes,
    requires_tt,
    scalar,
    tensor,
    transfer_nodes,
)


def mixed_chain(beta="0.0"):
    builder = StructuredSDFGBuilder("mixed_gemm")
    add_arguments(builder, np.float32, "A", "B", "Y")
    for name in ("X", "T"):
        builder.add_container(name, Pointer(scalar(np.float32)))
        builder.add_malloc_block(name, str(33 * 47 * 4))
    t = tensor(np.float32, (33, 47))
    builder.add_relu("A", t, "X", t)
    if beta != "0.0":
        builder.add_relu("A", t, "T", t)
    builder.add_gemm("X", "B", "T", "1.0", beta, "33", "47", "47", False, False)
    builder.add_elementwise_unary_op("abs", "T", t, "Y", t)
    builder.add_free_block("T")
    builder.add_free_block("X")
    sdfg = builder.move()
    assert expand(sdfg) == (2 if beta == "0.0" else 3)
    return sdfg


def test_mixed_gemm_transfers():
    sdfg = mixed_chain()
    sdfg.simplify()
    sdfg.schedule(TargetOptions("tenstorrent", "server"))
    sdfg.validate()
    assert any(
        node.get("implementation_type") == "TENSTORRENT_WithoutTransfers"
        for node in library_nodes(sdfg)
    )
    assert all(n["layout"] == "tiled" for n in transfer_nodes(sdfg))
    directions = [n["transfer_direction"] for n in transfer_nodes(sdfg)]
    assert directions.count(1) == 2
    assert directions.count(-1) == 1


@pytest.mark.tenstorrent()
@requires_tt
@pytest.mark.parametrize("beta", ["0.0", "1.0"])
def test_mixed_gemm_on_device(tmp_path, beta):
    compiled = compile_for_tt(mixed_chain(beta), tmp_path)
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (33, 47)).astype(np.float32)
    b = rng.uniform(-1, 1, (47, 47)).astype(np.float32)
    out = np.zeros_like(a)
    compiled(a, b, out)
    x = np.maximum(a, 0)
    assert_close(out, np.abs(x @ b + float(beta) * x), np.float32)


@pytest.mark.tenstorrent()
@requires_tt
def test_metalium_dot(tmp_path):
    builder = StructuredSDFGBuilder("metal_dot")
    add_arguments(builder, np.float32, "X", "Y")
    builder.add_container("result", scalar(np.float32))
    builder.set_return_type(scalar(np.float32))
    builder.add_dot("X", "Y", "result", "4000", "1", "1")
    builder.add_return("result")
    sdfg = builder.move()
    assert expand(sdfg) == 0
    compiled = compile_for_tt(sdfg, tmp_path)
    assert [n["layout"] for n in transfer_nodes(sdfg)] == ["flat"] * 4
    x = np.ones(4000, dtype=np.float32)
    assert_close(compiled(x, x), 4000, np.float32)


@pytest.mark.tenstorrent()
@requires_tt
def test_padded_gemm_runtime_beta(tmp_path):
    builder = StructuredSDFGBuilder("gemm_padded")
    add_arguments(builder, np.float32, "A", "B", "C")
    builder.add_container("scale", scalar(np.float32), is_argument=True)
    builder.add_gemm(
        "A", "B", "C", "1.0", "scale", "32", "32", "32", lda="36", ldb="36", ldc="36"
    )
    sdfg = builder.move()
    assert expand(sdfg) == 0
    compiled = compile_for_tt(sdfg, tmp_path)
    assert len(transfer_nodes(sdfg)) == 6
    rng = np.random.default_rng(0)
    a, b = (rng.uniform(-1, 1, (32, 36)).astype(np.float32) for _ in range(2))
    product = a[:, :32] @ b[:, :32]
    for beta in (0.0, 1.0):
        c = np.full_like(a, 3.0)
        if beta == 0.0:
            c[:, :32] = np.nan
        compiled(a, b, c, np.float32(beta))
        assert_close(c[:, :32], product + beta * 3, np.float32)
        np.testing.assert_array_equal(c[:, 32:], 3.0)


@pytest.mark.tenstorrent()
@requires_tt
def test_gemm_ignores_padding_of_resident_inputs(tmp_path):
    """exp(0) can leave ones in both inputs' implicit K padding."""
    builder = StructuredSDFGBuilder("gemm_resident_padding")
    add_arguments(builder, np.float32, "A", "B", "Y")
    t = tensor(np.float32, (47, 47))
    for src, dest in (("A", "X"), ("B", "Z")):
        builder.add_container(dest, Pointer(scalar(np.float32)))
        builder.add_malloc_block(dest, str(47 * 47 * 4))
        builder.add_elementwise_unary_op("exp", src, t, dest, t)
    builder.add_gemm("X", "Z", "Y", "1.0", "0.0", "47", "47", "47")
    builder.add_free_block("Z")
    builder.add_free_block("X")
    sdfg = builder.move()
    assert expand(sdfg) == 2
    compiled = compile_for_tt(sdfg, tmp_path)
    assert sum(n["transfer_direction"] == 1 for n in transfer_nodes(sdfg)) == 2
    a = np.zeros((47, 47), dtype=np.float32)
    b, y = a.copy(), a.copy()
    compiled(a, b, y)
    assert_close(y, np.full_like(y, 47.0), np.float32)

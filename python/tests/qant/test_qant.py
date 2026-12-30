import pytest
import numpy as np
import ml_dtypes

from docc.python import native

pytestmark = pytest.mark.qant


@native(target="qant")
def matmul_bf16(a, b):
    return a @ b


def test_matmul_bf16():

    M, K, N = 32, 48, 64
    A = np.random.rand(M, K).astype(ml_dtypes.bfloat16)
    B = np.random.rand(K, N).astype(ml_dtypes.bfloat16)

    C = matmul_bf16(A, B)
    C_ref = np.matmul(A, B).astype(ml_dtypes.bfloat16)
    np.testing.assert_allclose(C, C_ref, rtol=2e-2, atol=0)


def test_matmul_scaled_bf16():

    M, K, N = 32, 48, 64
    A = np.multiply(np.random.rand(M, K).astype(ml_dtypes.bfloat16), 10)
    B = np.multiply(np.random.rand(K, N).astype(ml_dtypes.bfloat16), 10)

    C = matmul_bf16(A, B)
    C_ref = np.matmul(A, B).astype(ml_dtypes.bfloat16)
    np.testing.assert_allclose(C, C_ref, rtol=3e-2, atol=0)


def test_two_matmul_bf16():

    M, K, N = 32, 48, 64
    A = np.random.rand(M, K).astype(ml_dtypes.bfloat16)
    B = np.random.rand(K, N).astype(ml_dtypes.bfloat16)
    C = np.random.rand(N, M).astype(ml_dtypes.bfloat16)
    temp1 = matmul_bf16(A, B)

    np.testing.assert_allclose(
        temp1, np.matmul(A, B).astype(ml_dtypes.bfloat16), rtol=2e-2, atol=0
    )

    # Like ml_dtypes, docc returns bfloat16 products in float32; feed the second matmul bfloat16 again
    temp1 = temp1.astype(ml_dtypes.bfloat16)
    D = matmul_bf16(temp1, C)
    D_ref = np.matmul(temp1, C).astype(ml_dtypes.bfloat16)
    np.testing.assert_allclose(D, D_ref, rtol=2e-2, atol=0)


@pytest.mark.xfail(
    strict=True,
    raises=RuntimeError,
    reason="docc's frontend multiplies the float32 product a @ b with bfloat16 c in a Float GEMM without "
    "casting c, which the BLAS node validation rejects (also on docc's own targets)",
)
def test_chained_matmul_bf16():
    @native(target="qant")
    def matmul_bf16_chained(a, b, c):
        return a @ b @ c

    M, K, N = 32, 48, 64
    A = np.random.rand(M, K).astype(ml_dtypes.bfloat16)
    B = np.random.rand(K, N).astype(ml_dtypes.bfloat16)
    C = np.random.rand(N, M).astype(ml_dtypes.bfloat16)
    D = matmul_bf16_chained(A, B, C)
    D_ref = (np.matmul(np.matmul(A, B), C)).astype(ml_dtypes.bfloat16)
    np.testing.assert_allclose(D, D_ref, rtol=2e-2, atol=0)


def test_einsum_matmul_bf16():
    @native(target="qant")
    def einsum_matmul_bf16(a, b):
        return np.einsum("ik,kj->ij", a, b)

    M, K, N = 32, 48, 64
    A = np.random.rand(M, K).astype(ml_dtypes.bfloat16)
    B = np.random.rand(K, N).astype(ml_dtypes.bfloat16)
    D = einsum_matmul_bf16(A, B)
    D_ref = (np.matmul(A, B)).astype(ml_dtypes.bfloat16)
    # docc's einsum accumulates in bfloat16, the reference in float32 (up to ~3.6% apart over 50 seeds)
    np.testing.assert_allclose(D, D_ref, rtol=5e-2, atol=0)


def test_einsum_batched_matmul_bf16():
    @native(target="qant")
    def batched_einsum_matmul_bf16(a, b):
        return np.einsum("bik,bkj->bij", a, b)

    M, K, N, P = 32, 48, 64, 4
    A = np.random.rand(P, M, K).astype(ml_dtypes.bfloat16)
    B = np.random.rand(P, K, N).astype(ml_dtypes.bfloat16)
    D = batched_einsum_matmul_bf16(A, B)
    D_ref = (np.matmul(A, B)).astype(ml_dtypes.bfloat16)
    # docc's einsum accumulates in bfloat16, the reference in float32
    np.testing.assert_allclose(D, D_ref, rtol=5e-2, atol=0)

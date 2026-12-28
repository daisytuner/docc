import os

from docc.python import native
import numpy as np
import pytest
import sys

# COR-1607 find a way to depend on target plugins being available or not for pytest
requires_tt = pytest.mark.skipif(
    not os.path.exists("/dev/tenstorrent") and not os.environ.get("TT_METAL_SIMULATOR"),
    reason="No TT Accelerator or ttsim simulator present",
)


@requires_tt
@pytest.mark.tenstorrent()
def test_scheduling_tt_matmul_large():
    @native(target="tenstorrent", category="server")
    def matmul_tt(A, B, C):
        C = A @ B

    M = 1024
    N = 1024
    K = 1024
    rng = np.random.default_rng(42)
    A = rng.random((M, K), dtype=np.float32)
    B = rng.random((K, N), dtype=np.float32)
    C = np.zeros((M, N), dtype=np.float32)

    matmul_tt(A, B, C)

    # The FPU reads fp32 operands with a TF32 mantissa, which biases the result by about -1e-3 relative error
    np.testing.assert_allclose(C, A @ B, rtol=2e-3, atol=1e-3)


@requires_tt
@pytest.mark.tenstorrent()
def test_scheduling_tt_elementwise_map():
    @native(target="tenstorrent", category="server")
    def fma_tt(a, b, c):
        for i in range(8192):
            c[i] = a[i] * b[i] + a[i]

    n = 8192
    a = np.random.rand(n).astype(np.float32)
    b = np.random.rand(n).astype(np.float32)
    c = np.zeros(n, dtype=np.float32)

    fma_tt(a, b, c)

    assert np.allclose(c, a * b + a, rtol=1e-3, atol=1e-3)

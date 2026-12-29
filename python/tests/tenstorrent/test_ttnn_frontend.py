"""End-to-end tests of the Tenstorrent target through docc's NumPy frontend."""

import ml_dtypes
import numpy as np
import pytest

from docc.python import native

from _tt_utils import assert_close, requires_tt

pytestmark = [pytest.mark.tenstorrent(), requires_tt]


@native(target="tenstorrent", category="server")
def add(a, b):
    return a + b


@native(target="tenstorrent", category="server")
def exp(a):
    return np.exp(a)


@native(target="tenstorrent", category="server")
def matmul(a, b):
    return a @ b


@native(target="tenstorrent", category="server")
def row_sums(a):
    return np.sum(a, axis=1)


@native(target="tenstorrent", category="server")
def mlp_layer(x, w, b):
    return np.maximum(x @ w + b, 0.0)


@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_add(dtype):
    rng = np.random.default_rng(0)
    a, b = (rng.uniform(-1, 1, (64, 128)).astype(dtype) for _ in range(2))
    assert_close(add(a, b), a.astype(np.float32) + b.astype(np.float32), dtype)


def test_exp():
    a = np.random.default_rng(0).uniform(-2, 2, (64, 128)).astype(np.float32)
    assert_close(exp(a), np.exp(a), np.float32)


@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_matmul(dtype):
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (64, 96)).astype(dtype)
    b = rng.uniform(-1, 1, (96, 128)).astype(dtype)
    assert_close(matmul(a, b), a.astype(np.float32) @ b.astype(np.float32), dtype)


def test_row_sums():
    a = np.random.default_rng(0).uniform(-1, 1, (64, 128)).astype(np.float32)
    assert_close(row_sums(a), np.sum(a, axis=1), np.float32)


def test_mlp_layer():
    """Nodes TT-NN does not cover (the broadcast bias) stay on the host next to the mapped ones."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (32, 64)).astype(np.float32)
    w = rng.uniform(-1, 1, (64, 128)).astype(np.float32)
    b = rng.uniform(-1, 1, (128,)).astype(np.float32)
    assert_close(mlp_layer(x, w, b), np.maximum(x @ w + b, 0.0), np.float32)

import numpy as np
import pytest
from docc.python import native


def test_matmul_operator():
    @native
    def matmul_op(a, b):
        return a @ b

    a = np.random.rand(10, 10)
    b = np.random.rand(10, 10)
    res = matmul_op(a, b)
    assert np.allclose(res, a @ b)


def test_numpy_matmul():
    @native
    def np_matmul(a, b):
        return np.matmul(a, b)

    a = np.random.rand(10, 10)
    b = np.random.rand(10, 10)
    res = np_matmul(a, b)
    assert np.allclose(res, np.matmul(a, b))


def test_numpy_dot_matvec():
    @native
    def np_dot_mv(a, b):
        return np.dot(a, b)

    a = np.random.rand(10, 10)
    b = np.random.rand(10)
    res = np_dot_mv(a, b)
    assert np.allclose(res, np.dot(a, b))


def test_matmul_slicing():
    @native
    def matmul_slice(a, b):
        return a[:10, :10] @ b[:10, :10]

    a = np.random.rand(20, 20)
    b = np.random.rand(20, 20)
    res = matmul_slice(a, b)
    assert np.allclose(res, a[:10, :10] @ b[:10, :10])


def test_matmul_operand_with_implicit_trailing_dimensions():
    # w[e] is w[e, :, :]: a matrix at offset e * 16 * 8, which a constant or a loaded index selects.
    @native
    def constant_expert(x, w, out):
        out[:] = x @ w[2]

    @native
    def selected_expert(x, w, idx, out):
        out[:] = x @ w[idx[0]]

    @native
    def returned_expert(x, w, idx):
        return x @ w[idx[0]]

    x = np.random.rand(4, 16)
    w = np.random.rand(3, 16, 8)
    out = np.zeros((4, 8))
    constant_expert(x, w, out)
    assert np.allclose(out, x @ w[2])
    out = np.zeros((4, 8))
    selected_expert(x, w, np.array([1]), out)
    assert np.allclose(out, x @ w[1])
    assert np.allclose(returned_expert(x, w, np.array([2])), x @ w[2])


def test_matmul_transposed_operands_into_temporary():
    @native
    def matmul_transposed(a, b):
        c = a.T @ b.T
        return c * 2.0

    a = np.random.rand(12, 10)
    b = np.random.rand(8, 12)
    res = matmul_transposed(a, b)
    assert np.allclose(res, (a.T @ b.T) * 2.0)


def test_matmul_operand_scaled_by_array():
    @native
    def matmul_gated(x, w1, w3, w2):
        g = x @ w1
        return ((g / (1 + np.exp(-g))) * (x @ w3)) @ w2

    x = np.random.rand(12, 10)
    w1 = np.random.rand(10, 8)
    w3 = np.random.rand(10, 8)
    w2 = np.random.rand(8, 6)
    res = matmul_gated(x, w1, w3, w2)
    g = x @ w1
    assert np.allclose(res, ((g / (1 + np.exp(-g))) * (x @ w3)) @ w2)


def test_matmul_plus_other_array():
    @native
    def residual(x, a, w, out):
        out[:] = x + a @ w

    @native
    def two_products(a, w, v, out):
        out[:] = (a @ w) + (a @ v)

    x, a, w, v = (np.random.rand(10, 10) for _ in range(4))
    out = np.zeros((10, 10))
    residual(x, a, w, out)
    assert np.allclose(out, x + a @ w)
    two_products(a, w, v, out)
    assert np.allclose(out, a @ w + a @ v)


def test_matmul_accumulates_into_scaled_target():
    @native
    def accumulate(a, w, out):
        out[:] = 0.5 * out + a @ w

    a, w = np.random.rand(10, 10), np.random.rand(10, 10)
    out = np.random.rand(10, 10)
    expected = 0.5 * out + a @ w
    accumulate(a, w, out)
    assert np.allclose(out, expected)


@pytest.mark.parametrize(
    "alpha,beta,nan_operand", [(1.5, -0.75, None), (0.0, 1.0, "a"), (1.0, 0.0, "out")]
)
def test_runtime_scaled_matmul_preserves_numpy_multiplication(alpha, beta, nan_operand):
    @native
    def accumulate(alpha, beta, a, b, out):
        out[:] = alpha * a @ b + beta * out

    rng = np.random.default_rng(42)
    a, b, out = rng.random((5, 3)), rng.random((3, 7)), rng.random((5, 7))
    if nan_operand == "a":
        a[0, :] = np.nan
    elif nan_operand == "out":
        out[0, :] = np.nan
    expected = alpha * a @ b + beta * out
    accumulate(alpha, beta, a, b, out)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


def test_matmul_broadcasting():
    # (2, 10, 10) @ (2, 10, 10) -> (2, 10, 10)
    @native
    def matmul_broadcast(a, b):
        return np.matmul(a, b)

    a = np.random.rand(2, 10, 10)
    b = np.random.rand(2, 10, 10)
    res = matmul_broadcast(a, b)
    assert np.allclose(res, np.matmul(a, b))


@pytest.mark.parametrize("shape,transposed", [((2, 3, 4), False), ((2, 3, 1, 4), True)])
def test_matmul_shared_weights(shape, transposed):
    @native
    def matmul(a, b):
        return a @ b

    @native
    def matmul_transposed(a, b):
        return a @ b.T

    rng = np.random.default_rng(42)
    a = rng.standard_normal(shape)
    b = rng.standard_normal((5, 4) if transposed else (4, 5))
    result = matmul_transposed(a, b) if transposed else matmul(a, b)
    np.testing.assert_allclose(
        result, a @ (b.T if transposed else b), rtol=1e-12, atol=1e-12
    )


def test_matmul_runtime_reshape_sizes():
    @native(symbolic_shapes=False)
    def contract(nr, nq, p, a, b):
        a[:] = np.reshape(np.reshape(a, (nr, nq, 1, p)) @ b, (nr, nq, p))

    rng = np.random.default_rng(42)
    a, b = rng.standard_normal((2, 3, 4)), rng.standard_normal((4, 4))
    expected = a @ b
    contract(2, 3, 4, a, b)
    np.testing.assert_allclose(a, expected, rtol=1e-12, atol=1e-12)


def test_matmul_matvec():
    @native
    def matmul_mv(a, b):
        return np.matmul(a, b)

    a = np.random.rand(10, 10)
    b = np.random.rand(10)
    res = matmul_mv(a, b)
    assert np.allclose(res, np.matmul(a, b))


def test_dot_product_operator():
    @native
    def dot_op(a, b) -> float:
        return a @ b

    a = np.random.rand(10)
    b = np.random.rand(10)
    res = dot_op(a, b)
    assert np.allclose(res, a @ b)


def test_dot_product_slicing_scalar():
    @native
    def dot_slice(a, b) -> float:
        return a[:5] @ b[:5]

    a = np.random.rand(10)
    b = np.random.rand(10)
    res = dot_slice(a, b)
    assert np.allclose(res, a[:5] @ b[:5])


def test_dot_of_float32_slices_in_a_loop():
    # Forward substitution, as polybench's trisolv: the dot of float32 rows computes in float32.
    @native
    def trisolv_f32(L, x, b):
        for i in range(x.shape[0]):
            x[i] = (b[i] - np.dot(L[i, :i], x[:i])) / L[i, i]

    n = 12
    L = (np.tril(np.random.rand(n, n)) + n * np.eye(n)).astype(np.float32)
    b = np.random.rand(n).astype(np.float32)
    x = np.zeros(n, dtype=np.float32)
    trisolv_f32(L, x, b)
    assert np.allclose(x, np.linalg.solve(L.astype(np.float64), b), rtol=1e-4)


def test_numpy_outer():
    @native
    def np_outer(a, b):
        return np.outer(a, b)

    a = np.random.rand(10)
    b = np.random.rand(10)
    res = np_outer(a, b)
    assert np.allclose(res, np.outer(a, b))


def test_outer_slicing():
    @native
    def outer_slice(a, b):
        return np.outer(a[:10], b[10:])

    a = np.random.rand(20)
    b = np.random.rand(20)
    res = outer_slice(a, b)
    assert np.allclose(res, np.outer(a[:10], b[10:]))


def test_outer_accumulate():
    @native
    def outer_acc(a, b, C):
        C[:] += np.outer(a, b)
        return C

    a = np.random.rand(10)
    b = np.random.rand(10)
    C = np.zeros((10, 10))
    expected = C.copy() + np.outer(a, b)

    res = outer_acc(a, b, C)
    assert np.allclose(res, expected)


def test_outer_double_accumulate():
    @native
    def outer_double_acc(
        a,
        b,
        c,
        d,
        C,
    ):
        C[:] += np.outer(a, b) + np.outer(c, d)
        return C

    a = np.random.rand(10)
    b = np.random.rand(10)
    c_arr = np.random.rand(10)
    d = np.random.rand(10)
    C = np.zeros((10, 10))
    expected = C.copy() + np.outer(a, b) + np.outer(c_arr, d)

    res = outer_double_acc(a, b, c_arr, d, C)
    assert np.allclose(res, expected)


def test_2d_addition():
    @native
    def add_2d(n: int):
        a = np.zeros((10, 10), dtype=float)
        b = np.zeros((10, 10), dtype=float)
        a[0, 0] = 1.0
        b[0, 0] = 2.0
        c = a + b
        return c

    res = add_2d(10)
    assert res[0, 0] == 3.0


def test_matmul_operator_float32():
    @native
    def matmul_op_f32(a, b):
        return a @ b

    a = np.random.rand(10, 10).astype(np.float32)
    b = np.random.rand(10, 10).astype(np.float32)
    res = matmul_op_f32(a, b)
    assert res.dtype == np.float32, f"Expected float32, got {res.dtype}"
    assert np.allclose(res, a @ b, rtol=1e-5)


def test_numpy_matmul_float32():
    @native
    def np_matmul_f32(a, b):
        return np.matmul(a, b)

    a = np.random.rand(10, 10).astype(np.float32)
    b = np.random.rand(10, 10).astype(np.float32)
    res = np_matmul_f32(a, b)
    assert res.dtype == np.float32, f"Expected float32, got {res.dtype}"
    assert np.allclose(res, np.matmul(a, b), rtol=1e-5)


def test_numpy_dot_matvec_float32():
    @native
    def np_dot_mv_f32(a, b):
        return np.dot(a, b)

    a = np.random.rand(10, 10).astype(np.float32)
    b = np.random.rand(10).astype(np.float32)
    res = np_dot_mv_f32(a, b)
    assert res.dtype == np.float32, f"Expected float32, got {res.dtype}"
    assert np.allclose(res, np.dot(a, b), rtol=1e-5)


def test_matmul_matvec_float32():
    @native
    def matmul_mv_f32(a, b):
        return np.matmul(a, b)

    a = np.random.rand(10, 10).astype(np.float32)
    b = np.random.rand(10).astype(np.float32)
    res = matmul_mv_f32(a, b)
    assert res.dtype == np.float32, f"Expected float32, got {res.dtype}"
    assert np.allclose(res, np.matmul(a, b), rtol=1e-5)


def test_matmul_chained_float32():
    @native
    def matmul_chained_f32(a, b, c):
        return (a @ b) @ c

    a = np.random.rand(8, 10).astype(np.float32)
    b = np.random.rand(10, 12).astype(np.float32)
    c = np.random.rand(12, 6).astype(np.float32)
    res = matmul_chained_f32(a, b, c)
    expected = (a @ b) @ c
    assert res.dtype == np.float32, f"Expected float32, got {res.dtype}"
    assert np.allclose(res, expected, rtol=1e-4)


def test_numpy_outer_float32():
    @native
    def np_outer_f32(a, b):
        return np.outer(a, b)

    a = np.random.rand(10).astype(np.float32)
    b = np.random.rand(10).astype(np.float32)
    res = np_outer_f32(a, b)
    assert res.dtype == np.float32, f"Expected float32, got {res.dtype}"
    assert np.allclose(res, np.outer(a, b), rtol=1e-5)


def test_chained_assignment_slice_matmul():
    """Chained multi-target assignment with a slice-matmul RHS.

    Regression test for the correlation-kernel pattern. The multi-target temp
    name previously collided with a container materialized while evaluating the
    RHS slice bound (e.g. ``i + 1``), leaving a stale scalar type on an array
    container ("Non-scalar tensors must reference pointer buffers").
    """

    @native
    def chained(M, data, corr):
        for i in range(M - 1):
            corr[i + 1 : M, i] = corr[i, i + 1 : M] = data[:, i] @ data[:, i + 1 : M]
        return corr

    M = 6
    data = np.random.rand(8, M)
    corr = np.zeros((M, M))
    res = chained(M, data, corr.copy())

    expected = np.zeros((M, M))
    for i in range(M - 1):
        expected[i + 1 : M, i] = expected[i, i + 1 : M] = (
            data[:, i] @ data[:, i + 1 : M]
        )
    assert np.allclose(res, expected)

"""NumPy's ``@`` on the MVM, with the precision the device delivers and no more.

The MVM multiplies int8 matrices exactly and writes the products rounded to float18, and the DPU reconstructs the
float result in float18, whose significand has 11 bits. So each float matmul runs as the Ozaki scheme (``ozaki1``) with
two 7-bit slices per float32 operand: 14 bits cover float18, where one slice, plain int8 quantization, is lossy, and
more slices emulate precision the DPU rounds away. Operands of narrower types take as many as their own precision
needs, one for FP8. Two slices take three int8 matmuls, the slice products ``A_1 B_1``,
``A_1 B_2`` and ``A_2 B_1``.

Every case uses the default options, as a user who does not think about precision does, and must
- compute ``@`` within three float18 unit roundoffs of the largest result: one for rounding the result, two for the
  float18 sums that reconstruct it from the slice products. On Metis, each operand's slices also carry the error of
  the reciprocal of its scales, which lookup tables compute to about 2.5 roundoffs; the reconstruction multiplies by
  the scales themselves, so that error stays in the result (power-of-two scales would cancel it). int8 quantization
  (about 5e-3, ten roundoffs) misses either way;
- run exactly three int8 matmuls on the MVM.
"""

import json

import numpy as np
import pytest
from axelera_testing import (
    FLOAT18_EPS,
    MATMUL_ROUNDINGS,
    axelera,
    float18_uniform,
    mvm_matmuls,
    not_yet,
    round_float18,
    uniform,
)
from docc.sdfg import (
    Pointer,
    PrimitiveType,
    Scalar,
    StructuredSDFGBuilder,
    TargetOptions,
    Tensor,
)
from traffic_testing import Traffic

TOLERANCE = MATMUL_ROUNDINGS * FLOAT18_EPS
OZAKI_MATMULS = 3


def _matmul_operator(a, b):
    return a @ b


def _matmul_transposed(a, b):
    return a @ b.T


def _matmul_function(a, b):
    return np.matmul(a, b)


@pytest.mark.parametrize("k", [3, 65])
def test_unaligned_k_packs_arguments_without_changing_public_shapes(k):
    a, b = _signed(8, k, seed=0), _signed(k, 64, seed=1)
    program = axelera(_matmul_operator)
    compiled = program.compile(a, b)
    for scale in (1, -0.5):
        x, weights = a * scale, b * scale
        original_x, original_weights = x.copy(), weights.copy()
        actual = compiled(x, weights)
        expected = x.astype(np.float64) @ weights.astype(np.float64)
        assert actual.shape == (8, 64)
        assert np.max(np.abs(actual - expected)) <= TOLERANCE * np.max(np.abs(expected))
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(weights, original_weights)
    assert mvm_matmuls(program.last_sdfg.to_json()) == OZAKI_MATMULS


def _short_contraction_of_intermediates(a, b):
    return (a * 2.0) @ (b - 1.0)


@pytest.mark.parametrize("k", [1, 4])
def test_short_contraction_of_intermediates_is_elementwise(k):
    # Fewer than a PWORD of K, computed on the device, which the host cannot pad: the RISC-V loads each row's K
    # elements of A and a datapath sums their products with B's rows. Small integers keep every product and sum exact.
    rng = np.random.default_rng(k)
    a = rng.integers(-4, 4, (2, k)).astype(np.float32)
    b = rng.integers(-4, 4, (k, 128)).astype(np.float32)
    program = axelera(_short_contraction_of_intermediates)
    np.testing.assert_array_equal(program(a, b), (a * 2.0) @ (b - 1.0))
    assert mvm_matmuls(program.last_sdfg) == 0


@pytest.mark.parametrize("shape", [(64, 64), (64, 128)])
def test_vector_outer_is_elementwise(shape):
    def outer(a, b):
        return np.outer(a, b)

    a, b = float18_uniform(shape[0], seed=0), float18_uniform(shape[1], seed=1)
    expected = round_float18(a[:, None] * b[None, :])
    program = axelera(outer)
    result = program(a, b)
    np.testing.assert_array_equal(result, expected)
    assert mvm_matmuls(program.last_sdfg) == 0


def test_shared_weight_batches_with_inplace_reshape():
    def doitgen(a, c4):
        a[:] = np.reshape(np.reshape(a, (2, 32, 1, 64)) @ c4, (2, 32, 64))

    a = _signed(2, 32, 64, seed=0)
    c4 = _signed(64, 64, seed=1)
    expected = a.astype(np.float64) @ c4.astype(np.float64)
    program = axelera(doitgen)
    program(a, c4)
    error = np.abs(a - expected).max() / np.abs(expected).max()
    assert error <= TOLERANCE
    assert mvm_matmuls(program.last_sdfg.to_json()) == OZAKI_MATMULS


def test_contraction_loops_use_the_mvm_by_default():
    def accumulate(a, b, out):
        for i in range(64):
            for j in range(64):
                for k in range(64):
                    out[i, j] += a[i, k] * b[k, j]

    a, b = uniform(64, 64), uniform(64, 64, seed=1)
    out = uniform(64, 64, seed=2)
    expected = out.astype(np.float64) + a.astype(np.float64) @ b.astype(np.float64)
    program = axelera(accumulate)
    program(a, b, out)
    error = np.abs(out - expected).max() / np.abs(expected).max()
    assert error <= TOLERANCE + FLOAT18_EPS
    assert mvm_matmuls(program.last_sdfg.to_json()) == OZAKI_MATMULS


def _signed(*shape, seed):
    return uniform(*shape, low=-1.0, seed=seed)


_CASES = [
    pytest.param(
        _matmul_operator,
        lambda: (_signed(128, 128, seed=0), _signed(128, 128, seed=1)),
        2,
        Traffic(
            bound_ddr=196608, bound_l1=196608, planned=262144, ddr=262144, l1=362496
        ),
        id="gemm_on_2_cores",
    ),
    # B's 1024 x 1280 int8 exceed an AI core's IMC (288 blocks of 64 x 64), so the cores split its columns.
    pytest.param(
        _matmul_operator,
        lambda: (_signed(64, 1024, seed=0), _signed(1024, 1280, seed=1)),
        None,
        Traffic(
            bound_ddr=5832704,
            bound_l1=5832704,
            planned=24228864,
            ddr=11075584,
            l1=24228864,
        ),
        id="weights_over_one_imc",
    ),
    pytest.param(
        _matmul_operator,
        lambda: (_signed(128, 128, seed=0), _signed(128, seed=1)),
        None,
        Traffic(bound_ddr=66560, bound_l1=66560, planned=332800, ddr=67328, l1=333312),
        id="gemv",
    ),
    pytest.param(
        _matmul_operator,
        lambda: (_signed(128, seed=0), _signed(128, 128, seed=1)),
        None,
        Traffic(bound_ddr=66560, bound_l1=66560, planned=201728, ddr=132864, l1=202240),
        id="vector_matrix",
    ),
    pytest.param(
        _matmul_operator,
        lambda: (_signed(128, 128, seed=0), _signed(128, 128, seed=1)),
        None,
        Traffic(
            bound_ddr=196608, bound_l1=196608, planned=430592, ddr=262144, l1=430592
        ),
        id="gemm",
    ),
    pytest.param(
        _matmul_operator,
        lambda: (_signed(128, 256, seed=0), _signed(256, 64, seed=1)),
        None,
        Traffic(
            bound_ddr=229376, bound_l1=229376, planned=461056, ddr=294912, l1=461056
        ),
        id="rectangular_gemm",
    ),
    pytest.param(
        _matmul_operator,
        lambda: (_signed(2, 128, 128, seed=0), _signed(2, 128, 128, seed=1)),
        None,
        # Each pair of cores multiplies one of the matrices. The products of a batch are scaled after all its rows,
        # through L2, rather than in each row's L1 as a single matrix's are.
        Traffic(
            bound_ddr=393216, bound_l1=393216, planned=524288, ddr=393216, l1=393216
        ),
        id="batched_gemm",
    ),
    pytest.param(
        _matmul_transposed,
        lambda: (_signed(128, 256, seed=0), _signed(64, 256, seed=1)),
        None,
        Traffic(
            bound_ddr=229376, bound_l1=229376, planned=592128, ddr=229376, l1=592128
        ),
        id="transposed_b",
    ),
    pytest.param(
        _matmul_function,
        lambda: (_signed(128, 128, seed=0), _signed(128, 128, seed=1)),
        None,
        Traffic(
            bound_ddr=196608, bound_l1=196608, planned=430592, ddr=262144, l1=430592
        ),
        id="np_matmul",
    ),
]


@pytest.mark.parametrize(("fn", "operands", "cores", "recorded"), _CASES)
def test_matmul_runs_at_float18_precision(fn, operands, cores, recorded, traffic):
    a, b = operands()
    program = axelera(fn, cores=cores)
    actual = program(a, b)
    expected = fn(a.astype(np.float64), b.astype(np.float64))

    error = np.abs(actual - expected).max() / np.abs(expected).max()
    assert error <= TOLERANCE, f"error {error:.1e}, allowed {TOLERANCE:.1e}"

    on_mvm = mvm_matmuls(program.last_sdfg.to_json())
    assert on_mvm == OZAKI_MATMULS, f"{on_mvm} int8 matmuls on the MVM"
    traffic.check(recorded)


def _runtime_gemm(alpha, beta, A, b, out):
    out[:] = alpha * A @ b + beta * out


def _chain_two(a, b, c):
    return a @ b @ c


def _chain_three(a, b, c, d):
    return a @ b @ c @ d


def _scaled_chain(alpha, beta, a, b, c, out):
    out[:] = alpha * a @ b @ c + beta * out


@pytest.mark.parametrize(
    "fn,contractions", [(_chain_two, 2), (_chain_three, 3)], ids=["two", "three"]
)
def test_chained_matmuls_compose_precision_and_mvm_products(fn, contractions):
    shapes = [(64, 128), (128, 64), (64, 128)] if contractions == 2 else [(64, 64)] * 4
    inputs = [
        uniform(*shape, high=0.125, seed=seed)
        for seed, shape in enumerate(shapes[: contractions + 1])
    ]
    program = axelera(fn)
    actual = program(*inputs)
    expected = fn(*(value.astype(np.float64) for value in inputs))
    # Nonnegative operands avoid cancellation when composing relative error bounds.
    tolerance = (1 + TOLERANCE) ** contractions - 1
    np.testing.assert_array_less(np.abs(actual - expected), tolerance * expected)
    assert mvm_matmuls(program.last_sdfg.to_json()) == (contractions * OZAKI_MATMULS)


def test_scaled_chained_matmuls_accumulate_into_the_initial_output():
    a = uniform(64, 64, high=0.125, seed=0)
    b = uniform(64, 64, high=0.125, seed=1)
    c = uniform(64, 64, high=0.125, seed=2)
    original = _signed(64, 64, seed=3)
    product = a.astype(np.float64) @ b.astype(np.float64) @ c.astype(np.float64)
    program = axelera(_scaled_chain)
    tolerance = (1 + TOLERANCE) ** 2 * (1 + 5 * FLOAT18_EPS) - 1
    for alpha, beta in [(1.5, -0.75), (-0.5, 0.0)]:
        out = original.copy()
        program(np.float32(alpha), np.float32(beta), a, b, c, out)
        expected = alpha * product + beta * original.astype(np.float64)
        scale = abs(alpha) * product + abs(beta) * np.abs(original)
        np.testing.assert_array_less(np.abs(out - expected), tolerance * scale)
    assert mvm_matmuls(program.last_sdfg.to_json()) == (2 * OZAKI_MATMULS)


@pytest.mark.parametrize("precision,products", [("int8", 1), ("ozaki1:2", 3)])
def test_typed_column_matmul_expands_to_row_result(precision, products):
    builder = StructuredSDFGBuilder("typed_matvec")
    element = Scalar(PrimitiveType.Float)
    for name in ("a", "x", "y"):
        builder.add_container(name, Pointer(element), True)
    builder.add_matmul_op(
        "a",
        Tensor(element, ["128", "64"]),
        "x",
        Tensor(element, ["64", "1"]),
        "y",
        Tensor(element, ["128", "1"]),
    )
    sdfg = builder.move()
    options = TargetOptions("axelera", "none")
    options.contraction_precision = precision
    sdfg.expand(options)
    sdfg.validate()

    def matmuls(value):
        if isinstance(value, dict):
            if value.get("code") == "ml::MatMul":
                yield value
            for item in value.values():
                yield from matmuls(item)
        elif isinstance(value, list):
            for item in value:
                yield from matmuls(item)

    found = list(matmuls(json.loads(sdfg.to_json())))
    assert len(found) == products
    assert all(node["layout_y"]["shape"] == ["1", "128"] for node in found)


def test_runtime_gemm_scalars_and_inplace_accumulation():
    a, b, original = (_signed(64, 64, seed=seed) for seed in range(3))
    program = axelera(_runtime_gemm)
    for alpha, beta in [(1.5, -0.75), (-0.5, 0.0)]:
        out = original.copy()
        expected = alpha * a.astype(np.float64) @ b.astype(
            np.float64
        ) + beta * original.astype(np.float64)
        program(np.float32(alpha), np.float32(beta), a, b, out)
        scale = abs(alpha) * (
            np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64))
        ) + abs(beta) * np.abs(original)
        np.testing.assert_array_less(
            np.abs(out - expected), (MATMUL_ROUNDINGS + 5) * FLOAT18_EPS * scale
        )
    assert mvm_matmuls(program.last_sdfg.to_json()) == OZAKI_MATMULS


def _rebound_residual(x, a, w):
    x = x + a @ w
    return x * 2.0


@not_yet("the frontend computes `x = x + a @ w` into the caller's x")
def test_rebinding_an_argument_leaves_it_unchanged():
    x, a, w = (_signed(128, 128, seed=seed) for seed in range(3))
    original = x.copy()
    actual = axelera(_rebound_residual)(x, a, w)
    np.testing.assert_array_equal(x, original)
    expected = _rebound_residual(original.astype(np.float64), a, w)
    assert np.abs(actual - expected).max() / np.abs(expected).max() <= TOLERANCE

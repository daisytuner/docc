"""Single-step neighborhoods with explicit aligned halos, not time-stepping Jacobi.

Each case keeps nonzero boundary data and checks every output against an input-derived float18 envelope.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from axelera_testing import FLOAT18_EPS, axelera, mvm_matmuls, round_float18, uniform
from docc.axelera import dma_bytes, l1_bytes, plan, to_axscript
from docc.sdfg import StructuredSDFG


def _check_schedule(compiled, sdfg, transposes=True, preserve_output=False):
    source = Path(compiled.lib_path).read_text()
    ir = sdfg.to_json()
    assert '"tile_copy"' in ir
    assert ('"ml::Copy"' in ir) == transposes
    # An output written in part starts, once, as a copy of the caller's array.
    assert bool(re.search(r"_(stencil|tile)_initial_output", source)) == preserve_output
    assert '"whole_tile"' in ir
    assert to_axscript(StructuredSDFG.parse(ir)) == source
    scheduled = plan(compiled.lib_path)
    # The plan tiles the neighborhood, which runs on one core in its program: no core writes what another reads.
    assert re.search(r"^_docc_num_cores = 1$", source, re.M)
    # Realigned tiles move the PWORDs around them, which the plan does not count.
    assert scheduled["bytes"] <= sum(dma_bytes(compiled.lib_path).values())
    assert len(re.findall(r"A.alloc_buffer\([^\n]*scope=A.DDR", source)) == 1
    pools = json.loads(
        (Path(compiled.lib_path).parent / "device/alto/model.atex.json").read_text()
    )["memory_pools"]
    workspace = sum(
        pool["size"] * pool["depth"]
        for pool in pools.values()
        if pool["memory"] == "l1"
    )
    assert 0 < workspace <= l1_bytes()
    return source, scheduled


def _five_point(a):
    return 0.2 * (
        a[1:-1, 63:-65]
        + a[1:-1, 64:-64]
        + a[1:-1, 65:-63]
        + a[:-2, 64:-64]
        + a[2:, 64:-64]
    )


@pytest.mark.parametrize("shape", [(64, 256), (256, 512)])
def test_five_point_aligned_halos(shape):
    rows, columns = shape
    a = uniform(rows + 2, columns + 128, low=-1.0, seed=42)
    program = axelera(_five_point)
    compiled = program.compile(a)
    for seed in (42, 43):
        x = uniform(*a.shape, low=-1.0, seed=seed)
        original = x.copy()
        actual = compiled(x)
        reference = _five_point(x.astype(np.float64))
        gamma = 8 * FLOAT18_EPS / (1 - 8 * FLOAT18_EPS)
        bound = gamma * _five_point(np.abs(x.astype(np.float64)))
        assert actual.shape == shape
        assert np.all(np.abs(actual - reference) <= bound)
        np.testing.assert_array_equal(x, original)
        rounded = round_float18(x)
        ordered = round_float18(rounded[1:-1, 63:-65] + rounded[1:-1, 64:-64])
        for neighbor in (
            rounded[1:-1, 65:-63],
            rounded[:-2, 64:-64],
            rounded[2:, 64:-64],
        ):
            ordered = round_float18(ordered + neighbor)
        np.testing.assert_array_equal(
            actual, round_float18(ordered * round_float18(0.2))
        )

    source, scheduled = _check_schedule(compiled, program.last_sdfg)
    assert "atomic.vector_transpose" in source
    assert mvm_matmuls(program.last_sdfg) == 0
    if rows == 64:
        assert scheduled["bytes"] <= a.nbytes + rows * columns * 4
        invalid = program.last_sdfg.to_json().replace('"interleaved"', '"stacked"')
        with pytest.raises(RuntimeError, match="accesses do not follow"):
            to_axscript(StructuredSDFG.parse(invalid))
    else:
        # The plan cuts the rows into tiles, which its program stages one at a time.
        assert re.search(r"_tile\d+ in A\.serial\(", source)


def _vertical_three_point(a):
    return 0.25 * (a[:-2, :] + a[1:-1, :] + a[2:, :])


def _nine_point(a):
    return 0.125 * (
        a[:-2, 63:-65]
        + a[:-2, 64:-64]
        + a[:-2, 65:-63]
        + a[1:-1, 63:-65]
        + a[1:-1, 64:-64]
        + a[1:-1, 65:-63]
        + a[2:, 63:-65]
        + a[2:, 64:-64]
        + a[2:, 65:-63]
    )


def _nonlinear_radius_two(a):
    return a[2:-2, 62:-66] * a[2:-2, 66:-62] + a[:-4, 64:-64]


@pytest.mark.parametrize(
    "kernel,input_shape,output_shape,roundings,transposes",
    [
        (_vertical_three_point, (66, 256), (64, 256), 5, False),
        (_nine_point, (66, 384), (64, 256), 12, True),
        (_nonlinear_radius_two, (68, 384), (64, 256), 6, True),
    ],
    ids=["directional", "diagonal", "nonlinear-radius-two"],
)
def test_additional_neighborhoods(
    kernel, input_shape, output_shape, roundings, transposes
):
    a = uniform(*input_shape, low=-1.0, seed=19)
    original = a.copy()
    program = axelera(kernel)
    compiled = program.compile(a)
    actual = compiled(a)
    reference = kernel(a.astype(np.float64))
    gamma = roundings * FLOAT18_EPS / (1 - roundings * FLOAT18_EPS)
    magnitude = kernel(np.abs(a.astype(np.float64)))
    assert actual.shape == output_shape
    assert np.all(np.abs(actual - reference) <= gamma * magnitude)
    np.testing.assert_array_equal(a, original)
    source, _ = _check_schedule(compiled, program.last_sdfg, transposes)
    assert ("atomic.vector_transpose" in source) == transposes


def _five_point_into(a, b):
    b[1:-1, 64:-64] = 0.2 * (
        a[1:-1, 63:-65]
        + a[1:-1, 64:-64]
        + a[1:-1, 65:-63]
        + a[:-2, 64:-64]
        + a[2:, 64:-64]
    )


def _vertical_into(a, b):
    b[1:-1, :] = 0.25 * (a[:-2, :] + a[1:-1, :] + a[2:, :])


@pytest.mark.parametrize(
    "kernel,reference,shape,halo,roundings",
    [
        (_five_point_into, _five_point, (64, 256), 64, 8),
        (_five_point_into, _five_point, (256, 512), 64, 8),
        (_vertical_into, _vertical_three_point, (64, 256), 0, 5),
    ],
    ids=["padded-interior", "multiple-tiles", "row-boundaries"],
)
def test_interior_writeback_preserves_boundary_bits(
    kernel, reference, shape, halo, roundings
):
    rows, columns = shape
    a = uniform(rows + 2, columns + 2 * halo, low=-1.0, seed=42)
    program = axelera(kernel)
    compiled = program.compile(a, uniform(*a.shape))
    interior = (slice(1, -1), slice(halo, -halo) if halo else slice(None))
    untouched = np.ones(a.shape, dtype=bool)
    untouched[interior] = False
    for seed in (1, 2):
        x = uniform(*a.shape, low=-1.0, seed=seed)
        original_x = x.copy()
        b = uniform(*a.shape, low=-1.0, seed=seed + 3)
        bits = b.view(np.uint32)
        bits[0, 0] = 0x80000000  # Negative zero.
        bits[0, -1] = 0x7FC12345  # A NaN payload must survive without arithmetic.
        original_bits = bits.copy()
        compiled(x, b)
        expected = reference(x.astype(np.float64))
        gamma = roundings * FLOAT18_EPS / (1 - roundings * FLOAT18_EPS)
        assert np.all(
            np.abs(b[interior] - expected)
            <= gamma * reference(np.abs(x.astype(np.float64)))
        )
        np.testing.assert_array_equal(bits[untouched], original_bits[untouched])
        np.testing.assert_array_equal(x, original_x)
    _check_schedule(compiled, program.last_sdfg, bool(halo), preserve_output=True)


def _vertical_with_other_writer(a, b):
    b[0, :] = 2.0
    b[1:-1, :] = 0.25 * (a[:-2, :] + a[1:-1, :] + a[2:, :])


def test_partial_output_keeps_what_other_writers_store():
    """The output starts as the caller's values once, so the row another step writes before the stencil survives,
    as fdtd_2d's `ey[0, :] = _fict_[t]` before `ey[1:, :] -= ...`."""
    a = uniform(66, 256, low=-1.0)
    b = uniform(66, 256, low=-1.0, seed=1)
    expected = b.copy()
    expected[0, :] = 2.0
    axelera(_vertical_with_other_writer)(a, b)
    reference = _vertical_three_point(a.astype(np.float64))
    gamma = 5 * FLOAT18_EPS / (1 - 5 * FLOAT18_EPS)
    assert np.all(
        np.abs(b[1:-1, :] - reference)
        <= gamma * _vertical_three_point(np.abs(a.astype(np.float64)))
    )
    np.testing.assert_array_equal(b[[0, -1], :], expected[[0, -1], :])


def _compact_five_point(a, b):
    b[1:-1, 1:-1] = 0.2 * (
        a[1:-1, :-2] + a[1:-1, 1:-1] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1]
    )


def test_compact_rows_merge_partial_pwords_on_device():
    a = uniform(66, 66, low=-1.0, seed=4)
    b = uniform(66, 66, low=-1.0, seed=7)
    boundary = np.ones(b.shape, dtype=bool)
    boundary[1:-1, 1:-1] = False
    b.view(np.uint32)[0, 0] = 0x7FC12345
    b.view(np.uint32)[-1, -1] = 0x80000000
    original = b.view(np.uint32).copy()
    program = axelera(_compact_five_point)
    compiled = program.compile(a, b)
    compiled(a, b)
    x = round_float18(a)
    value = round_float18(x[1:-1, :-2] + x[1:-1, 1:-1])
    for neighbor in (x[1:-1, 2:], x[:-2, 1:-1], x[2:, 1:-1]):
        value = round_float18(value + neighbor)
    np.testing.assert_array_equal(
        b[1:-1, 1:-1], round_float18(value * round_float18(0.2))
    )
    np.testing.assert_array_equal(b.view(np.uint32)[boundary], original[boundary])
    _check_schedule(compiled, program.last_sdfg, preserve_output=True)


def _ragged_five_point(a, b):
    b[1:-1, 1:-1] = 0.2 * (
        a[1:-1, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] + a[2:, 1:-1] + a[:-2, 1:-1]
    )


@pytest.mark.parametrize("shape", [(150, 150), (100, 260)], ids=["148x148", "98x258"])
def test_ragged_interiors_clip_the_last_tiles(shape):
    """Interiors that are not whole 64x64 tiles: the last tile along each axis computes in full in L1, but copies only
    what lies in the domain, so the boundary keeps its bits."""
    a = uniform(*shape, low=-1.0, seed=8)
    b = uniform(*shape, low=-1.0, seed=9)
    b.view(np.uint32)[0, 0] = 0x7FC12345
    b.view(np.uint32)[-1, -1] = 0x80000000
    original = b.view(np.uint32).copy()
    boundary = np.ones(shape, dtype=bool)
    boundary[1:-1, 1:-1] = False
    program = axelera(_ragged_five_point)
    compiled = program.compile(a, b)
    compiled(a, b)
    x = round_float18(a)
    value = round_float18(x[1:-1, 1:-1] + x[1:-1, :-2])
    for neighbor in (x[1:-1, 2:], x[2:, 1:-1], x[:-2, 1:-1]):
        value = round_float18(value + neighbor)
    np.testing.assert_array_equal(
        b[1:-1, 1:-1], round_float18(value * round_float18(0.2))
    )
    np.testing.assert_array_equal(b.view(np.uint32)[boundary], original[boundary])
    _check_schedule(compiled, program.last_sdfg, preserve_output=True)

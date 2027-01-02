"""Loops written over Python ranges: which of them the Axelera target runs as datapaths, as the dependences between
their iterations decide, and that every one of them still computes what Python does, bit for bit.

The operands are float18s and every loop rounds at most once, which float32 computes exactly before rounding it to
float18 as the DPU does (see ops/test_float18.py); sums add small integers, exact in any order. So a value misplaced,
lost or read twice shows."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from axelera_testing import (
    FLOAT18_EPS,
    axelera,
    float18_uniform,
    not_yet,
    round_float18,
    small_integers,
)


def _independent(a, b, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + b[i]


def _independent_nest(a, out):
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = a[i, j] * 2.0


def _read_ahead(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i + 64]


def _shift_in_place(a):
    for i in range(a.shape[0] - 64):
        a[i] = a[i + 64] * 2.0


def _prefix_sum(a, b):
    for i in range(1, a.shape[0]):
        a[i] = a[i - 1] + b[i]


def _sum_into_element(a, out):
    out[0] = 0.0
    for i in range(a.shape[0]):
        out[0] = out[0] + a[i]


def _sum_into_float32(a):
    s = np.float32(0.0)
    for i in range(a.shape[0]):
        s = s + a[i]
    return s


def _sum_into_python_float(a):
    s = 0.0
    for i in range(a.shape[0]):
        s = s + a[i]
    return s


def _transpose(a, out):
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            out[j, i] = a[i, j]


def _zeros(*shape):
    return np.zeros(shape, np.float32)


def _assert_same(fn, args):
    """Runs ``fn`` compiled for Axelera and as Python on copies of ``args``, checks that their results are the same float18s,
    and returns the compiled program."""
    compiled_args = [arg.copy() for arg in args]
    python_args = [arg.copy() for arg in args]
    program = axelera(fn)
    compiled = program(*compiled_args)
    expected = fn(*python_args)
    actual, expected = (
        (compiled_args, python_args) if compiled is None else ([compiled], [expected])
    )
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, round_float18(e))
    return program


# Loops whose iterations are independent, or reduce into one value: each must run on datapaths and compute what
# Python does.
_DATAPATH_LOOPS = [
    pytest.param(
        _independent,
        lambda: [float18_uniform(512), float18_uniform(512, seed=1), _zeros(512)],
        id="independent",
    ),
    pytest.param(
        _independent_nest,
        lambda: [float18_uniform(4, 128), _zeros(4, 128)],
        id="independent_nest",
    ),
    # Reading ahead from another array does not make the iterations depend on each other.
    pytest.param(
        _read_ahead, lambda: [float18_uniform(576), _zeros(512)], id="read_ahead"
    ),
    pytest.param(
        _sum_into_float32, lambda: [small_integers(512)], id="sum_into_scalar"
    ),
    pytest.param(
        _sum_into_element,
        lambda: [small_integers(512), _zeros(1)],
        id="sum_into_element",
    ),
    pytest.param(
        _sum_into_python_float,
        lambda: [small_integers(512)],
        id="sum_into_python_float",
    ),
    pytest.param(
        _transpose,
        lambda: [float18_uniform(128, 128), _zeros(128, 128)],
        id="transposing_nest",
        marks=not_yet("transposing loop nests need a layout copy"),
    ),
]


@pytest.mark.parametrize(("fn", "args"), _DATAPATH_LOOPS)
def test_runs_on_datapaths(fn, args):
    program = _assert_same(fn, args())
    assert "AXELERA" in program.last_sdfg.loop_report()


@pytest.mark.parametrize(
    ("fn", "args", "obstacle"),
    [
        (
            _shift_in_place,
            lambda: [float18_uniform(576)],
            "depend on each other through a",
        ),
        (
            _prefix_sum,
            lambda: [float18_uniform(512), float18_uniform(512, seed=1)],
            "its body uses its counter i",
        ),
    ],
    ids=["anti", "flow"],
)
def test_dependent_iterations_are_rejected(fn, args, obstacle):
    with pytest.raises(RuntimeError, match=obstacle):
        axelera(fn).compile(*args())


# Sequential loops: their iterations run in order, so they may depend on each other. The AI cores run the body once and
# replay its tasks for the remaining iterations, so the module does not grow with the trip count.


def _increment_once(a):
    for t in range(1):
        a[:] = a + 1.0


def _increment_thrice(a):
    for t in range(3):
        a[:] = a + 1.0


def _increment_64_times(a):
    for t in range(64):
        a[:] = a + 1.0


# Short constant loops whose body reads the counter are unrolled instead.
def _adds_counter(a):
    for t in range(3):
        a[:] = a + t


def _ping_pong(a, b):
    for t in range(3):
        b[:] = a + 1.0
        a[:] = b * 2.0


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        pytest.param(_increment_once, lambda: [small_integers(512)], id="one_trip"),
        pytest.param(
            _increment_thrice, lambda: [small_integers(512)], id="three_trips"
        ),
        pytest.param(_increment_64_times, lambda: [small_integers(512)], id="64_trips"),
        pytest.param(_adds_counter, lambda: [small_integers(512)], id="counter_value"),
        # Both arrays are read after the previous iteration wrote them.
        pytest.param(
            _ping_pong,
            lambda: [small_integers(512), small_integers(512, seed=1)],
            id="ping_pong",
        ),
    ],
)
def test_sequential_loops_run_in_order(fn, args):
    _assert_same(fn, args())


def _kernel_tasks(compiled):
    """The tasks of each AI core's kernel; a module on one core has its tasks at the top level."""
    atex = json.loads(
        (Path(compiled.lib_path).parent / "device/alto/model.atex.json").read_text()
    )
    return [kernel["tasks"] for kernel in atex.get("aicore_kernels", [atex])]


def test_sequential_loop_body_is_emitted_once():
    a = small_integers(512)
    few = axelera(_increment_thrice).compile(a.copy())
    many = axelera(_increment_64_times).compile(a.copy())
    few_source = Path(few.lib_path).read_text()
    many_source = Path(many.lib_path).read_text()
    assert few_source.count("A.Datapath()") == many_source.count("A.Datapath()")
    for few_tasks, many_tasks in zip(
        _kernel_tasks(few), _kernel_tasks(many), strict=True
    ):
        assert len(few_tasks) == len(many_tasks)
        # The begin and end marker of the one loop on each core.
        assert (
            sum(
                task.get("function_name", "").startswith("_docc_loop")
                for task in many_tasks
            )
            == 2
        )


def _jacobi(a, b):
    for t in range(3):
        b[1:-1, 64:-64] = 0.2 * (
            a[1:-1, 63:-65]
            + a[1:-1, 64:-64]
            + a[1:-1, 65:-63]
            + a[:-2, 64:-64]
            + a[2:, 64:-64]
        )
        a[1:-1, 64:-64] = 0.2 * (
            b[1:-1, 63:-65]
            + b[1:-1, 64:-64]
            + b[1:-1, 65:-63]
            + b[:-2, 64:-64]
            + b[2:, 64:-64]
        )


def _five_point_float18(source, target):
    """One step as the DPU computes it: inputs rounded to float18 once, then every operation in source order."""
    x = round_float18(source)
    total = round_float18(x[1:-1, 63:-65] + x[1:-1, 64:-64])
    for neighbor in (x[1:-1, 65:-63], x[:-2, 64:-64], x[2:, 64:-64]):
        total = round_float18(total + neighbor)
    target[1:-1, 64:-64] = round_float18(total * round_float18(np.float32(0.2)))


def _run_resident(fn, *args):
    """Runs @p fn, a time loop of stencils, and checks that its arrays stay in L1 across the loop: the plan keeps the
    loop inside one core's block, whose program stages them before it and copies them back after it, so its steps move
    nothing over the DMA."""
    compiled = axelera(fn).compile(*args)
    compiled(*args)
    source = Path(compiled.lib_path).read_text()
    begin = source.index('A.extern("_docc_loop_c0"')
    body = source[begin : source.index('A.extern("_docc_loop_c0"', begin + 1)]
    assert "scope=A.DDR" not in body and "_docc_scratch" not in body


def test_time_loop_of_stencils_runs_on_device():
    a = float18_uniform(66, 384, low=-1.0, seed=3)
    b = float18_uniform(66, 384, low=-1.0, seed=4)
    b.view(np.uint32)[0, 0] = 0x7FC12345  # A NaN payload on the boundary must survive.
    expected_a, expected_b = a.copy(), b.copy()
    for _ in range(3):
        _five_point_float18(expected_a, expected_b)
        _five_point_float18(expected_b, expected_a)
    _run_resident(_jacobi, a, b)
    np.testing.assert_array_equal(a.view(np.uint32), expected_a.view(np.uint32))
    np.testing.assert_array_equal(b.view(np.uint32), expected_b.view(np.uint32))


def _uses_counter(a, n):
    for t in range(n):
        a[:] = a + t


@pytest.mark.parametrize(
    ("fn", "args", "obstacle"),
    [
        # Replayed bodies are the same tasks every iteration; a counter may only select what the RISC-V reads.
        (
            _uses_counter,
            lambda: [small_integers(512), 3],
            "its body uses its counter t other than to select elements",
        ),
    ],
    ids=["counter_in_body"],
)
def test_sequential_loops_that_cannot_replay_are_rejected(fn, args, obstacle):
    with pytest.raises(RuntimeError, match=obstacle):
        axelera(fn).compile(*args())


def _compact_jacobi(a, b):
    for t in range(3):
        b[1:-1, 1:-1] = 0.2 * (
            a[1:-1, :-2] + a[1:-1, 1:-1] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1]
        )
        a[1:-1, 1:-1] = 0.2 * (
            b[1:-1, :-2] + b[1:-1, 1:-1] + b[1:-1, 2:] + b[:-2, 1:-1] + b[2:, 1:-1]
        )


def _compact_five_point_float18(source, target):
    x = round_float18(source)
    total = round_float18(x[1:-1, :-2] + x[1:-1, 1:-1])
    for neighbor in (x[1:-1, 2:], x[:-2, 1:-1], x[2:, 1:-1]):
        total = round_float18(total + neighbor)
    target[1:-1, 1:-1] = round_float18(total * round_float18(np.float32(0.2)))


def test_time_loop_of_compact_stencils_runs_on_device():
    """Rows of 66 elements start within PWORDs: the AI core realigns every tile copy (see test_stencils.py)."""
    a = float18_uniform(66, 66, low=-1.0, seed=3)
    b = float18_uniform(66, 66, low=-1.0, seed=4)
    expected_a, expected_b = a.copy(), b.copy()
    for _ in range(3):
        _compact_five_point_float18(expected_a, expected_b)
        _compact_five_point_float18(expected_b, expected_a)
    _run_resident(_compact_jacobi, a, b)
    np.testing.assert_array_equal(a.view(np.uint32), expected_a.view(np.uint32))
    np.testing.assert_array_equal(b.view(np.uint32), expected_b.view(np.uint32))


def _runtime_trips(a, n):
    for t in range(1, n):
        a[:] = a + 1.0


def test_trip_count_of_an_argument_is_read_on_device():
    """One module runs as many iterations as its argument asks for; the body runs at least once, so the host refuses
    fewer."""
    program = axelera(_runtime_trips)
    compiled = program.compile(small_integers(512), 4)
    for n in (2, 4, 9):
        a = small_integers(512, seed=n)
        expected = a + (n - 1)
        compiled(a, n)
        np.testing.assert_array_equal(a, expected)
    a = small_integers(512)
    original = a.copy()
    with pytest.raises(ValueError, match="iterations"):
        compiled(a, 1)
    np.testing.assert_array_equal(a, original)


def _npbench_jacobi_2d(TSTEPS, A, B):
    for t in range(1, TSTEPS):
        B[1:-1, 1:-1] = 0.2 * (
            A[1:-1, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:] + A[2:, 1:-1] + A[:-2, 1:-1]
        )
        A[1:-1, 1:-1] = 0.2 * (
            B[1:-1, 1:-1] + B[1:-1, :-2] + B[1:-1, 2:] + B[2:, 1:-1] + B[:-2, 1:-1]
        )


def _npbench_step_float18(source, target):
    x = round_float18(source)
    total = round_float18(x[1:-1, 1:-1] + x[1:-1, :-2])
    for neighbor in (x[1:-1, 2:], x[2:, 1:-1], x[:-2, 1:-1]):
        total = round_float18(total + neighbor)
    target[1:-1, 1:-1] = round_float18(total * round_float18(np.float32(0.2)))


def test_npbench_jacobi_2d_runs_on_device():
    """NPBench's kernel as written, at its S size: a runtime step count, rows of 150 elements and a 148x148 interior,
    which is not whole 64x64 tiles."""
    n, steps = 150, 6
    i = np.arange(n, dtype=np.float64).reshape(-1, 1)
    j = np.arange(n, dtype=np.float64)
    a = (i * (j + 2) / n).astype(np.float32)
    b = (i * (j + 3) / n).astype(np.float32)
    expected_a, expected_b = a.copy(), b.copy()
    for _ in range(1, steps):
        _npbench_step_float18(expected_a, expected_b)
        _npbench_step_float18(expected_b, expected_a)
    _run_resident(_npbench_jacobi_2d, steps, a, b)
    np.testing.assert_array_equal(a.view(np.uint32), expected_a.view(np.uint32))
    np.testing.assert_array_equal(b.view(np.uint32), expected_b.view(np.uint32))


@pytest.mark.parametrize("n", [300], ids=["tiles"])
def test_time_loop_of_stencils_keeps_arrays_larger_than_a_tile_in_l1(n):
    """Arrays that fit the L1 staging budget, though the stencils compute them in several tiles of each axis."""
    steps = 4
    rng = np.random.default_rng(n)
    a = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    expected_a, expected_b = a.copy(), b.copy()
    for _ in range(1, steps):
        _npbench_step_float18(expected_a, expected_b)
        _npbench_step_float18(expected_b, expected_a)
    _run_resident(_npbench_jacobi_2d, steps, a, b)
    np.testing.assert_array_equal(a.view(np.uint32), expected_a.view(np.uint32))
    np.testing.assert_array_equal(b.view(np.uint32), expected_b.view(np.uint32))


def test_time_loop_of_stencils_in_rows_of_partial_pwords_runs_in_bands():
    """Arrays the L1 staging budget does not hold, in rows of 6.25 PWORDs: the bands' blocks start at row 0 and span
    multiples of 4 rows, whole PWORDs, so no two cores write back into one PWORD; the copies back between bands merge
    the PWORDs the interior shares with the boundary."""
    n, steps = 400, 17
    rng = np.random.default_rng(n)
    a = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    expected_a, expected_b = a.copy(), b.copy()
    for _ in range(1, steps):
        _npbench_step_float18(expected_a, expected_b)
        _npbench_step_float18(expected_b, expected_a)
    compiled = axelera(_npbench_jacobi_2d).compile(steps, a, b)
    compiled(steps, a, b)
    np.testing.assert_array_equal(a.view(np.uint32), expected_a.view(np.uint32))
    np.testing.assert_array_equal(b.view(np.uint32), expected_b.view(np.uint32))
    source = Path(compiled.lib_path).read_text()
    assert "__ot_shadow_A" in source and "__ot_shadow_B" in source
    assert re.search(r'_docc_trip_counts = \[.*\("TSTEPS", 1, -?\d+, 8\)', source)


def test_time_loop_of_stencils_beyond_the_staging_budget_runs_in_bands_of_overlapping_tiles():
    """Arrays the L1 staging budget does not hold, with rows of whole PWORDs: each core keeps its block of rows and the
    halo that a band of steps reaches around it, recomputing the halo rather than exchanging it (see SOAP's
    time_tiling and OverlappedTiling), so the arrays move once per band instead of once per step."""
    n, steps = 384, 17
    rng = np.random.default_rng(n)
    a = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    expected_a, expected_b = a.copy(), b.copy()
    for _ in range(1, steps):
        _npbench_step_float18(expected_a, expected_b)
        _npbench_step_float18(expected_b, expected_a)
    compiled = axelera(_npbench_jacobi_2d).compile(steps, a, b)
    compiled(steps, a, b)
    np.testing.assert_array_equal(a.view(np.uint32), expected_a.view(np.uint32))
    np.testing.assert_array_equal(b.view(np.uint32), expected_b.view(np.uint32))
    source = Path(compiled.lib_path).read_text()
    assert "__ot_shadow_A" in source and "__ot_shadow_B" in source
    # The bands' loop counts the steps divided by the band's height.
    assert re.search(r'_docc_trip_counts = \[.*\("TSTEPS", 1, -?\d+, 8\)', source)

def _vertical_steps(TSTEPS, A, B):
    for t in range(1, TSTEPS):
        B[1:-1, :] = 0.25 * (A[:-2, :] + A[1:-1, :] + A[2:, :])
        A[1:-1, :] = 0.25 * (B[:-2, :] + B[1:-1, :] + B[2:, :])


def _vertical_step_float18(source, target):
    x = round_float18(source)
    total = round_float18(round_float18(x[:-2, :] + x[1:-1, :]) + x[2:, :])
    target[1:-1, :] = round_float18(total * round_float18(np.float32(0.25)))


def test_time_loop_of_vertical_stencils_keeps_compact_rows_in_l1():
    """Rows of 150 elements, which the program stages in rows of whole PWORDs; the stencils, which read no other
    column, take tiles of 64 rows."""
    n, steps = 150, 5
    rng = np.random.default_rng(1)
    a = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    expected_a, expected_b = a.copy(), b.copy()
    for _ in range(1, steps):
        _vertical_step_float18(expected_a, expected_b)
        _vertical_step_float18(expected_b, expected_a)
    _run_resident(_vertical_steps, steps, a, b)
    np.testing.assert_array_equal(a.view(np.uint32), expected_a.view(np.uint32))
    np.testing.assert_array_equal(b.view(np.uint32), expected_b.view(np.uint32))


def _npbench_fdtd_2d(TMAX, ex, ey, hz, _fict_):
    for t in range(TMAX):
        ey[0, :] = _fict_[t]
        ey[1:, :] -= 0.5 * (hz[1:, :] - hz[:-1, :])
        ex[:, 1:] -= 0.5 * (hz[:, 1:] - hz[:, :-1])
        hz[:-1, :-1] -= 0.7 * (ex[:-1, 1:] - ex[:-1, :-1] + ey[1:, :-1] - ey[:-1, :-1])


def test_npbench_fdtd_2d_runs_on_device():
    """NPBench's kernel as written, at its S size: a runtime step count, a row filled from the element the counter
    selects (on the RISC-V, as rows of 220 elements are not whole PWORDs), and updates in place at shifted views.
    Random fields make any misplaced element an error of their magnitude; the rest is at most four float18 roundings
    per update and step."""
    steps, rows, columns = 20, 200, 220
    rng = np.random.default_rng(7)
    fields = [rng.uniform(-1.0, 1.0, (rows, columns)) for _ in range(3)]
    fict = np.arange(steps, dtype=np.float64)
    device = [field.astype(np.float32) for field in fields]
    axelera(_npbench_fdtd_2d)(steps, *device, fict.astype(np.float32))
    _npbench_fdtd_2d(steps, *fields, fict)
    for actual, expected in zip(device, fields, strict=True):
        error = np.abs(actual - expected).max() / np.abs(expected).max()
        assert error <= steps * 4 * FLOAT18_EPS

"""ROCm MMA (rocwmma) expansion tests for ``GpuMmaEinsumTransform``.

The sibling ``test_mma_transform.py`` drives ``GpuMmaTransform`` over an explicit
``MatMulNode``. Here we instead recreate the *raw* offloaded matmul loop nest the
frontend emits (see ``__docc_GraphModule71`` dot dumps): two grid maps, two
sequential tile loops, a sequential ``Reduce`` over K and an ``fma`` tasklet
``C[i,j] += A[i,k] * B[k,j]``. ``GpuMmaEinsumTransform`` then detects that nest as
an einsum matmul and lowers it to tensor-core MMA.

The expanded kernel is only compiled & executed on the matching GPU
(``DOCC_ROCM_ARCH`` names the arch under test); otherwise we exercise the pure
apply/decline logic, which needs no device.

The matmul-nest builders are arch-agnostic (keyed off the target arch name), so a
separate CUDA-marked ``expand_executes`` test reuses them to cover the basic
tensor-core path on whatever CUDA device is present. That test does not sweep
architectures: it queries the current arch and skips when it has no MMA support.
Backend-specific skip rules and block-size choices intentionally live in the
per-backend tests, since they are expected to diverge.
"""

from pathlib import Path

import numpy as np
import pytest
from _type_helpers import expect_type

PYTEST_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "pytestOutput"

from docc.sdfg import (
    AnalysisManager,
    Block,
    BufferLifecycle,
    CudaArch,
    DataTransferDirection,
    GpuMmaEinsumTransform,
    IfElse,
    LocalStorage,
    LoopTiling,
    MmaBlockSize,
    BlockCounts,
    Pointer,
    PrimitiveType,
    RocmArch,
    Scalar,
    ScheduleType,
    Sequence,
    StorageType,
    StructuredLoop,
    StructuredSDFGBuilder,
    TargetLevel,
    TaskletCode,
)
from docc.compiler.compiled_sdfg import CompiledSDFG

HALF = Scalar(PrimitiveType.Half)
HALF_BYTES = 2


def _ceil_div(a, b):
    return -(-a // b)


# --- Backend selection for the arch-agnostic generators ----------------------
# The matmul nest builders below are shared between the ROCm tests and the CUDA
# ``expand_executes`` test; the per-backend bits (device storage, offload
# schedule, transfer blocks, compile target) are keyed off the arch name
# (``gfx*`` -> ROCm, ``sm_*`` -> CUDA).


def _is_cuda(arch_name):
    return arch_name.startswith("sm_")


def _dev_pointer(arch_name):
    storage = (
        StorageType.NV_Generic() if _is_cuda(arch_name) else StorageType.AMD_Generic()
    )
    return Pointer(HALF, storage)


def _offload_schedule(arch_name, level, count):
    factory = (
        ScheduleType.cuda_offload if _is_cuda(arch_name) else ScheduleType.rocm_offload
    )
    return factory(level, count)


def _add_offloading_block(builder, arch_name, hc, dc, direction, lifecycle, dev, size):
    if _is_cuda(arch_name):
        builder.add_cuda_offloading_block(hc, dc, direction, lifecycle, dev, size)
    else:
        builder.add_rocm_offloading_block(hc, dc, direction, lifecycle, dev, size)


def _compile_backend(arch_name):
    return "cuda" if _is_cuda(arch_name) else "rocm"


# --- Bare-binding equivalents of the gym loop/access helpers (see agent_rocm.py) ---


def _find_access_in_sequence(seq, container, want_read=True):
    """Recursively find an AccessNode for ``container`` in a body sequence."""
    for i in range(len(seq)):
        child = seq[i]
        if isinstance(child, Block):
            primary = child.dataflow.reads if want_read else child.dataflow.writes
            fallback = child.dataflow.writes if want_read else child.dataflow.reads
            for node in list(primary) + list(fallback):
                if node.data == container:
                    return node
        elif isinstance(child, StructuredLoop):
            found = _find_access_in_sequence(child.body, container, want_read)
            if found is not None:
                return found
        elif isinstance(child, Sequence):
            found = _find_access_in_sequence(child, container, want_read)
            if found is not None:
                return found
        elif isinstance(child, IfElse):
            for case_idx in range(child.size):
                found = _find_access_in_sequence(
                    child.case(case_idx), container, want_read
                )
                if found is not None:
                    return found
    return None


def _access_in_loop(loop, container, want_read=True):
    node = _find_access_in_sequence(loop.body, container, want_read)
    if node is None:
        raise ValueError(f"No access to {container!r} found in loop {loop.indvar!r}")
    return node


def _localize_operands(builder, a_name, b_name, k_panel_blocks=2, transpose_b=False):
    """Stage the A and B global tiles into LDS per K-panel.

    Mirrors ``agent_rocm.py`` Step 5: the expander's K-block loop ``tile_k0`` is
    strip-mined into panels of ``k_panel_blocks`` MMA blocks and LocalStorage
    localizes each read operand on the inner (per-panel) loop ``tile_k0``.
    """
    am = AnalysisManager(builder)
    k_loop = expect_type(
        am.loop_analysis().find_loop_by_indvar("tile_k0"), StructuredLoop
    )
    tiling = LoopTiling(k_loop, k_panel_blocks, True)
    assert tiling.can_be_applied(builder, am)
    tiling.apply(builder, am)

    for container in (a_name, b_name):
        am = AnalysisManager(builder)
        k_loop = expect_type(
            am.loop_analysis().find_loop_by_indvar("tile_k0"), StructuredLoop
        )
        access = _access_in_loop(k_loop, container, want_read=True)
        ls = LocalStorage(
            k_loop,
            access,
            swizzle_layout=False,
            lane_contiguous=False,
            transpose_layout=transpose_b and container == b_name,
        )
        assert ls.can_be_applied(
            builder, am
        ), f"LocalStorage should apply for {container}"
        ls.apply(builder, am)


def _add_einsum_mma_nest(
    builder, M, N, K, tile_m, tile_n, a, b, c, arch_name, swap_operands=False
):
    """Build the raw matmul loop nest ``c[i,j] += a[i,k] * b[k,j]`` (row-major).

    Grid maps tile the ``M x N`` output by ``tile_m x tile_n``; the two inner
    sequential loops walk one tile and the sequential ``Reduce`` accumulates over
    ``K``. Returns the ``_i1`` tile loop -- the outermost loop of the MMA block
    that ``GpuMmaEinsumTransform`` is applied to. ``swap_operands`` writes the
    product as ``b * a`` so B is the einsum's first input.
    """
    dev = _dev_pointer(arch_name)

    # Grid: X_GRID over columns (_j1_tile0), Y_GRID over rows (_i1_tile0).
    builder.begin_map(
        "_j1_tile0",
        "0",
        str(N),
        str(tile_n),
        _offload_schedule(arch_name, TargetLevel.X_GRID, _ceil_div(N, tile_n)),
    )
    builder.begin_map(
        "_i1_tile0",
        "0",
        str(M),
        str(tile_m),
        _offload_schedule(arch_name, TargetLevel.Y_GRID, _ceil_div(M, tile_m)),
    )

    # Sequential tile loops + K reduction.
    loop_i1 = builder.begin_for("_i1", "_i1_tile0", f"_i1_tile0 + {tile_m}", "1")
    builder.begin_for("_j1", "_j1_tile0", f"_j1_tile0 + {tile_n}", "1")
    builder.begin_reduce("_k0", "0", str(K), "1", [("add", c)])

    blk = builder.add_block()
    a_in = builder.add_access(blk, a)
    b_in = builder.add_access(blk, b)
    c_in = builder.add_access(blk, c)
    c_out = builder.add_access(blk, c)
    fma = builder.add_tasklet(
        blk, TaskletCode.fp_fma, ["_in1", "_in2", "_in3"], ["_out"]
    )
    builder.add_memlet(
        blk, a_in, "", fma, "_in2" if swap_operands else "_in1", f"{K}*_i1 + _k0", dev
    )
    builder.add_memlet(
        blk, b_in, "", fma, "_in1" if swap_operands else "_in2", f"_j1 + {N}*_k0", dev
    )
    builder.add_memlet(blk, c_in, "", fma, "_in3", f"{N}*_i1 + _j1", dev)
    builder.add_memlet(blk, fma, "_out", c_out, "", f"{N}*_i1 + _j1", dev)

    builder.end_reduce()
    builder.end_for()
    builder.end_for()
    builder.end_map()
    builder.end_map()

    return loop_i1


def _build_offloaded_einsum_mma(M, N, K, tile_m, tile_n, arch_name):
    """Device-only matmul nest (kernel arguments, no host transfers)."""
    builder = StructuredSDFGBuilder("test_mma_einsum")
    dev = _dev_pointer(arch_name)
    i32 = Scalar(PrimitiveType.Int32)

    builder.add_container("A", dev, is_argument=True)
    builder.add_container("B", dev, is_argument=True)
    builder.add_container("C", dev, is_argument=True)
    for nm in ("_j1_tile0", "_i1_tile0", "_i1", "_j1", "_k0"):
        builder.add_container(nm, i32)

    loop_i1 = _add_einsum_mma_nest(
        builder, M, N, K, tile_m, tile_n, "A", "B", "C", arch_name
    )
    return builder, loop_i1


ARCHES = ["gfx1201", "gfx90a"]

# (m_blocks, n_blocks) tile shapes the 16-wide MMA supports: 1x1, 2x2, 4x4.
ALIGNED = [
    (1024, 1024, 1024, 16, 16),
    (1024, 1024, 1024, 32, 32),
    (1024, 1024, 1024, 64, 64),
]


@pytest.mark.parametrize("arch_name", ARCHES)
@pytest.mark.parametrize(
    "M,N,K,tile_m,tile_n",
    ALIGNED,
    ids=[f"{m}x{n}x{k}_{tm}x{tn}" for (m, n, k, tm, tn) in ALIGNED],
)
def test_mma_einsum_expand_applies(arch_name, M, N, K, tile_m, tile_n):
    arch = RocmArch.get_from_name(arch_name)
    builder, loop_i1 = _build_offloaded_einsum_mma(M, N, K, tile_m, tile_n, arch_name)
    am = AnalysisManager(builder)
    xform = GpuMmaEinsumTransform(loop_i1, arch)

    assert xform.can_be_applied(
        builder, am
    ), f"aligned {tile_m}x{tile_n} einsum tile should expand on {arch_name}"
    xform.apply(builder, am)
    assert xform.matched

    sdfg = builder.move()
    sdfg.validate()


def _iter_library_nodes(seq):
    """Yield every LibraryNode under a Sequence, recursing into loops/sequences/ifs."""
    for i in range(len(seq)):
        child = seq[i]
        if isinstance(child, Block):
            yield from child.dataflow.library_nodes
        elif isinstance(child, StructuredLoop):
            yield from _iter_library_nodes(child.body)
        elif isinstance(child, Sequence):
            yield from _iter_library_nodes(child)
        elif isinstance(child, IfElse):
            for case_idx in range(child.size):
                yield from _iter_library_nodes(child.case(case_idx))


def _applied_mma_block_size(sdfg):
    """The 'MxNxK' block the single emitted GpuMmaMatmul node uses (its to_str()
    reads e.g. 'GpuMma(32x32x8: ROCM_MMA)')."""
    for node in _iter_library_nodes(sdfg.root):
        if node.code == "gpu::GpuMmaMatmul":
            text = node.to_str()
            return text[text.index("(") + 1 : text.index(":")].strip()
    return None


# ---------------------------------------------------------------------------
# Execution: only on the matching GPU (DOCC_ROCM_ARCH names the arch under test).
# ---------------------------------------------------------------------------


def _build_executable_einsum_mma(
    M, N, K, tile_m, tile_n, arch_name, swap_operands=False
):
    """Full runnable matmul: host args, device buffers, H2D/D2H transfers, kernel."""
    builder = StructuredSDFGBuilder("test_mma_einsum_exec")
    host = Pointer(HALF)
    dev = _dev_pointer(arch_name)
    i32 = Scalar(PrimitiveType.Int32)

    builder.add_container("A", host, is_argument=True)
    builder.add_container("B", host, is_argument=True)
    builder.add_container("C", host, is_argument=True)
    builder.add_container("dA", dev)
    builder.add_container("dB", dev)
    builder.add_container("dC", dev)
    for nm in ("_j1_tile0", "_i1_tile0", "_i1", "_j1", "_k0"):
        builder.add_container(nm, i32)

    def off(hc, dc, direction, lifecycle, elems):
        _add_offloading_block(
            builder,
            arch_name,
            hc,
            dc,
            direction,
            lifecycle,
            dev,
            f"{elems} * {HALF_BYTES}",
        )

    off("A", "dA", DataTransferDirection.H2D, BufferLifecycle.ALLOC, M * K)
    off("B", "dB", DataTransferDirection.H2D, BufferLifecycle.ALLOC, K * N)
    off("C", "dC", DataTransferDirection.H2D, BufferLifecycle.ALLOC, M * N)

    loop_i1 = _add_einsum_mma_nest(
        builder, M, N, K, tile_m, tile_n, "dA", "dB", "dC", arch_name, swap_operands
    )

    off("C", "dC", DataTransferDirection.D2H, BufferLifecycle.FREE, M * N)
    off("dA", "dA", DataTransferDirection.NONE, BufferLifecycle.FREE, 0)
    off("dB", "dB", DataTransferDirection.NONE, BufferLifecycle.FREE, 0)

    return builder, loop_i1


# Block sizes only available on CDNA (gfx90a); ignored (and so skipped) elsewhere.
_CDNA_ONLY_BLOCKS = {"32x32x8"}

# (M, N, K, tile_m, tile_n, block_size): block_size is an optional 'MxNxK' hint;
# when set, the expansion must emit that exact MMA block.
EXEC_CASES = [
    (32, 32, 32, 16, 16, None),
    (64, 64, 32, 16, 16, None),
    (32, 32, 32, 32, 32, None),
    (64, 64, 32, 64, 64, "32x32x8"),
]


def _exec_case_id(case):
    m, n, k, tm, tn, bs = case
    return f"{m}x{n}x{k}_{tm}x{tn}" + (f"_{bs}" if bs else "")


def _assert_matmul_close(C, ref):
    # Relative L2: fp16 output rounding is ~5e-4; a wrong or transposed product is O(1).
    rel = np.linalg.norm(C.astype(np.float32) - ref) / np.linalg.norm(ref)
    assert rel < 1e-2, f"relative L2 error {rel}"


def _run_expand_executes(
    arch, arch_name, M, N, K, tile_m, tile_n, block_size, swap_operands, output_dir
):
    """Arch-agnostic ``expand_executes`` body: build the offloaded matmul nest,
    lower it to MMA, compile for the arch's backend, run it and verify ``A @ B``.

    Callers own the backend-specific skip rules and ``block_size`` choice; this
    helper only assumes the expansion is expected to apply.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    builder, loop_i1 = _build_executable_einsum_mma(
        M, N, K, tile_m, tile_n, arch_name, swap_operands
    )
    builder.dump(output_dir, "init", True, True)

    am = AnalysisManager(builder)
    hint = MmaBlockSize.parse(block_size) if block_size else None
    xform = GpuMmaEinsumTransform(loop_i1, arch, hint)
    assert xform.can_be_applied(builder, am)
    xform.apply(builder, am)
    assert xform.matched
    sdfg = builder.move()

    sdfg.dump(output_dir, "expanded", True, True)
    sdfg.validate()
    if block_size:
        assert _applied_mma_block_size(sdfg) == block_size

    lib_path = sdfg._compile(str(output_dir), _compile_backend(arch_name))
    compiled = CompiledSDFG(lib_path, sdfg)

    rng = np.random.default_rng(0)
    A = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    B = (rng.standard_normal((K, N)) * 0.1).astype(np.float16)
    C = np.zeros((M, N), dtype=np.float16)

    compiled(A.reshape(-1), B.reshape(-1), C.reshape(-1))

    _assert_matmul_close(C, A.astype(np.float32) @ B.astype(np.float32))


@pytest.mark.rocm()
@pytest.mark.parametrize("swap_operands", [False, True], ids=["ab", "ba"])
@pytest.mark.parametrize("arch_name", ARCHES)
@pytest.mark.parametrize(
    "M,N,K,tile_m,tile_n,block_size",
    EXEC_CASES,
    ids=[_exec_case_id(c) for c in EXEC_CASES],
)
def test_mma_einsum_expand_executes(
    arch_name, M, N, K, tile_m, tile_n, block_size, swap_operands
):
    if RocmArch.current_name() != arch_name:
        pytest.skip(f"DOCC_ROCM_ARCH ({RocmArch.current_name()}) != {arch_name}")
    if block_size in _CDNA_ONLY_BLOCKS and arch_name != "gfx90a":
        pytest.skip(f"{block_size} MMA block is CDNA-only; not on {arch_name}")

    output_dir = (
        PYTEST_OUTPUT_DIR
        / f"mma_einsum_{arch_name}_{M}x{N}x{K}_{tile_m}x{tile_n}_{block_size}_{swap_operands}_executes"
    )
    _run_expand_executes(
        RocmArch.get_current(),
        arch_name,
        M,
        N,
        K,
        tile_m,
        tile_n,
        block_size,
        swap_operands,
        output_dir,
    )


# CUDA only supports the 16x16x16 WMMA block, so there is no block-size hint to
# sweep; the apply/decline logic is covered by the ROCm tests. We just exercise a
# few representative tile shapes on whatever CUDA device is present.
CUDA_EXEC_CASES = [
    (32, 32, 32, 16, 16),
    (64, 64, 32, 16, 16),
    (32, 32, 32, 32, 32),
]


@pytest.mark.cuda()
@pytest.mark.parametrize("swap_operands", [False, True], ids=["ab", "ba"])
@pytest.mark.parametrize(
    "M,N,K,tile_m,tile_n",
    CUDA_EXEC_CASES,
    ids=[f"{m}x{n}x{k}_{tm}x{tn}" for (m, n, k, tm, tn) in CUDA_EXEC_CASES],
)
def test_mma_einsum_expand_executes_cuda(M, N, K, tile_m, tile_n, swap_operands):
    try:
        arch = CudaArch.get_current()
        if (arch is None) or (not arch.has_mma):
            pytest.skip(f"unsupported CUDA arch {CudaArch.current_name()}")
    except RuntimeError:
        pytest.skip("no CUDA device available")
    arch_name = arch.name

    output_dir = (
        PYTEST_OUTPUT_DIR
        / f"mma_einsum_{arch_name}_{M}x{N}x{K}_{tile_m}x{tile_n}_{swap_operands}_executes"
    )
    _run_expand_executes(
        arch, arch_name, M, N, K, tile_m, tile_n, None, swap_operands, output_dir
    )


# ---------------------------------------------------------------------------
# LocalStorage: stage A/B into LDS after the MMA einsum expansion (agent_rocm Step 5).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_name", ARCHES)
@pytest.mark.parametrize(
    "M,N,K,tile_m,tile_n",
    ALIGNED,
    ids=[f"{m}x{n}x{k}_{tm}x{tn}" for (m, n, k, tm, tn) in ALIGNED],
)
def test_mma_einsum_local_storage_applies(arch_name, M, N, K, tile_m, tile_n):
    arch = RocmArch.get_from_name(arch_name)
    builder, loop_i1 = _build_offloaded_einsum_mma(M, N, K, tile_m, tile_n, arch_name)

    am = AnalysisManager(builder)
    xform = GpuMmaEinsumTransform(loop_i1, arch)
    assert xform.can_be_applied(builder, am)
    xform.apply(builder, am)
    assert xform.matched

    _localize_operands(builder, "A", "B")

    sdfg = builder.move()
    sdfg.validate()


@pytest.mark.rocm()
@pytest.mark.parametrize("arch_name", ARCHES)
@pytest.mark.parametrize(
    "M,N,K,tile_m,tile_n,block_size",
    EXEC_CASES,
    ids=[_exec_case_id(c) for c in EXEC_CASES],
)
def test_mma_einsum_local_storage_executes(
    arch_name, M, N, K, tile_m, tile_n, block_size
):
    if RocmArch.current_name() != arch_name:
        pytest.skip(f"DOCC_ROCM_ARCH ({RocmArch.current_name()}) != {arch_name}")
    if block_size in _CDNA_ONLY_BLOCKS and arch_name != "gfx90a":
        pytest.skip(f"{block_size} MMA block is CDNA-only; not on {arch_name}")
    arch = RocmArch.get_current()

    output_dir = (
        PYTEST_OUTPUT_DIR
        / f"mma_einsum_ls_{arch_name}_{M}x{N}x{K}_{tile_m}x{tile_n}_{block_size}_executes"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    builder, loop_i1 = _build_executable_einsum_mma(M, N, K, tile_m, tile_n, arch_name)

    am = AnalysisManager(builder)
    hint = MmaBlockSize.parse(block_size) if block_size else None
    xform = GpuMmaEinsumTransform(loop_i1, arch, hint)
    assert xform.can_be_applied(builder, am)
    xform.apply(builder, am)
    assert xform.matched

    builder.dump(output_dir, "expanded", True, True)

    _localize_operands(builder, "dA", "dB")

    builder.dump(output_dir, "localized", True, True)
    sdfg = builder.move()
    sdfg.validate()
    if block_size:
        assert _applied_mma_block_size(sdfg) == block_size

    lib_path = sdfg._compile(str(output_dir), "rocm")
    compiled = CompiledSDFG(lib_path, sdfg)

    rng = np.random.default_rng(0)
    A = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    B = (rng.standard_normal((K, N)) * 0.1).astype(np.float16)
    C = np.zeros((M, N), dtype=np.float16)

    compiled(A.reshape(-1), B.reshape(-1), C.reshape(-1))

    ref = A.astype(np.float32) @ B.astype(np.float32)
    _assert_matmul_close(C, ref)


# ---------------------------------------------------------------------------
# Register blocking: each wave owns wave_tile_m x wave_tile_n MMA blocks.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wave_tile", [(3, 1), (1, 3), (0, 1)], ids=["3x1", "1x3", "0x1"]
)
def test_mma_einsum_wave_tile_must_divide(wave_tile):
    builder, loop_i1 = _build_offloaded_einsum_mma(1024, 1024, 1024, 64, 64, "gfx90a")
    am = AnalysisManager(builder)
    xform = GpuMmaEinsumTransform(
        loop_i1,
        RocmArch.get_from_name("gfx90a"),
        wave_tiling_hint=BlockCounts(*wave_tile),
    )
    assert not xform.can_be_applied(builder, am)


WAVE_TILES = [(1, 1), (2, 2), (1, 4), (4, 1), (4, 4)]


@pytest.mark.rocm()
@pytest.mark.parametrize("localize", [False, True], ids=["global", "lds"])
@pytest.mark.parametrize(
    "wave_tile", WAVE_TILES, ids=[f"wt{m}x{n}" for (m, n) in WAVE_TILES]
)
def test_mma_einsum_wave_tile_executes(wave_tile, localize):
    arch_name = RocmArch.current_name()
    if arch_name not in ARCHES:
        pytest.skip(f"unsupported DOCC_ROCM_ARCH {arch_name}")
    M, N, K, tile = 128, 128, 64, 64
    output_dir = (
        PYTEST_OUTPUT_DIR
        / f"mma_einsum_wt_{arch_name}_wt{wave_tile[0]}x{wave_tile[1]}_{localize}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    builder, loop_i1 = _build_executable_einsum_mma(M, N, K, tile, tile, arch_name)
    am = AnalysisManager(builder)
    xform = GpuMmaEinsumTransform(
        loop_i1, RocmArch.get_current(), wave_tiling_hint=BlockCounts(*wave_tile)
    )
    assert xform.can_be_applied(builder, am)
    xform.apply(builder, am)
    assert xform.matched
    if localize:
        _localize_operands(builder, "dA", "dB")

    sdfg = builder.move()
    sdfg.validate()
    lib_path = sdfg._compile(str(output_dir), "rocm")

    generated = "\n".join(p.read_text() for p in output_dir.rglob("*rocm.cpp"))
    assert generated.count("mma_sync(") == wave_tile[0] * wave_tile[1]

    rng = np.random.default_rng(0)
    A = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    B = (rng.standard_normal((K, N)) * 0.1).astype(np.float16)
    C = np.zeros((M, N), dtype=np.float16)
    CompiledSDFG(lib_path, sdfg)(A.reshape(-1), B.reshape(-1), C.reshape(-1))

    _assert_matmul_close(C, A.astype(np.float32) @ B.astype(np.float32))


# ---------------------------------------------------------------------------
# Raw 32x32x8 MFMA atom (CDNA): register-vector fragments, own lane layouts.
# ---------------------------------------------------------------------------

MFMA32_CASES = [
    # (tile, wave_tile, staging)
    (32, (1, 1), "global"),
    (64, (1, 1), "global"),
    (64, (2, 2), "global"),
    (64, (1, 1), "lds"),
    (64, (1, 1), "lds_kmajor_b"),
    (64, (2, 2), "lds_kmajor_b"),
]


@pytest.mark.rocm()
@pytest.mark.parametrize(
    "tile,wave_tile,staging",
    MFMA32_CASES,
    ids=[f"t{t}_wt{w[0]}x{w[1]}_{s}" for (t, w, s) in MFMA32_CASES],
)
def test_mma_einsum_mfma32_executes(tile, wave_tile, staging):
    arch_name = RocmArch.current_name()
    if arch_name != "gfx90a":
        pytest.skip(f"raw 32x32x8 MFMA runs on CDNA (gfx90a), not {arch_name}")
    M, N, K = 128, 128, 64
    output_dir = (
        PYTEST_OUTPUT_DIR
        / f"mma_einsum_mfma32_t{tile}_wt{wave_tile[0]}x{wave_tile[1]}_{staging}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    builder, loop_i1 = _build_executable_einsum_mma(M, N, K, tile, tile, arch_name)
    am = AnalysisManager(builder)
    block_hint = MmaBlockSize.parse("32x32x8")
    xform = GpuMmaEinsumTransform(
        loop_i1,
        RocmArch.get_current(),
        wave_tiling_hint=BlockCounts(*wave_tile),
        block_size_hint=block_hint,
    )
    assert xform.can_be_applied(builder, am)
    xform.apply(builder, am)
    assert xform.matched
    if staging != "global":
        _localize_operands(builder, "dA", "dB", transpose_b=staging == "lds_kmajor_b")

    sdfg = builder.move()
    sdfg.validate()
    lib_path = sdfg._compile(str(output_dir), "rocm")

    generated = "\n".join(p.read_text() for p in output_dir.rglob("*rocm.cpp"))
    assert "rocwmma::" not in generated
    assert (
        generated.count("__builtin_amdgcn_mfma_f32_32x32x8f16(")
        == wave_tile[0] * wave_tile[1]
    )

    rng = np.random.default_rng(0)
    A = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    B = (rng.standard_normal((K, N)) * 0.1).astype(np.float16)
    C0 = (rng.standard_normal((M, N)) * 0.1).astype(np.float16)
    C = C0.copy()
    CompiledSDFG(lib_path, sdfg)(A.reshape(-1), B.reshape(-1), C.reshape(-1))

    _assert_matmul_close(
        C, C0.astype(np.float32) + A.astype(np.float32) @ B.astype(np.float32)
    )

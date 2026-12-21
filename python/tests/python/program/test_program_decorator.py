import ctypes
import glob
import sys
import os
import pytest
import numpy as np
import docc.sdfg

from docc.python import native


def test_simple_scalars():
    @native
    def scalar_func(a, b, c):
        pass

    # Trigger build with sample arguments
    compiled = scalar_func.compile(1.0, 2, True)
    sdfg = scalar_func.last_sdfg

    assert isinstance(sdfg, docc.sdfg.StructuredSDFG)
    assert sdfg.declaration("a").primitive_type == docc.sdfg.PrimitiveType.Double
    assert sdfg.declaration("b").primitive_type == docc.sdfg.PrimitiveType.Int64
    assert sdfg.declaration("c").primitive_type == docc.sdfg.PrimitiveType.Bool


def test_numpy_scalars():
    @native
    def numpy_scalar_func(a, b, c):
        pass

    # Trigger build
    compiled = numpy_scalar_func.compile(np.float32(1.0), np.int32(2), np.float64(3.0))
    sdfg = numpy_scalar_func.last_sdfg

    assert isinstance(sdfg, docc.sdfg.StructuredSDFG)
    assert sdfg.declaration("a").primitive_type == docc.sdfg.PrimitiveType.Float
    assert sdfg.declaration("b").primitive_type == docc.sdfg.PrimitiveType.Int32
    assert sdfg.declaration("c").primitive_type == docc.sdfg.PrimitiveType.Double


def test_arrays_runtime():
    @native
    def array_func(A, B):
        pass

    # Trigger build with arrays
    A_arr = np.zeros(10, dtype=np.float32)
    B_arr = np.zeros(20, dtype=np.int32)
    compiled = array_func.compile(A_arr, B_arr)
    sdfg = array_func.last_sdfg

    assert isinstance(sdfg, docc.sdfg.StructuredSDFG)
    a_type = sdfg.declaration("A")
    assert isinstance(a_type, docc.sdfg.Pointer)
    assert a_type.pointee_type.primitive_type == docc.sdfg.PrimitiveType.Float


def test_array_arguments_pass_their_element_type():
    @native
    def array_func(A, B):
        pass

    compiled = array_func.compile(
        np.zeros(10, dtype=np.float32), np.zeros(20, dtype=np.int32)
    )
    arg_types = dict(zip(compiled.arg_names, compiled.arg_types))

    assert arg_types["A"] == ctypes.POINTER(ctypes.c_float)
    assert arg_types["B"] == ctypes.POINTER(ctypes.c_int32)


def test_arrays_multidim():
    @native
    def multidim_func(A):
        pass

    # Trigger build with multidim array
    A_arr = np.zeros((10, 20), dtype=np.float64)
    compiled = multidim_func.compile(A_arr)
    sdfg = multidim_func.last_sdfg

    assert isinstance(sdfg, docc.sdfg.StructuredSDFG)
    a_type = sdfg.declaration("A")
    assert isinstance(a_type, docc.sdfg.Pointer)
    assert a_type.pointee_type.primitive_type == docc.sdfg.PrimitiveType.Double


@pytest.mark.parametrize("symbolic_shapes", [False, True])
def test_arrays_record_allocation_size(symbolic_shapes):
    @native(symbolic_shapes=symbolic_shapes)
    def sized_func(A, B):
        pass

    A_arr = np.zeros((10, 20), dtype=np.float64)
    B_arr = np.zeros((4, 6), dtype=np.float32)[:, ::2]
    sdfg = sized_func.to_sdfg(A_arr, B_arr)

    a_size = sdfg.declaration("A").storage_type.allocation_size
    b_size = sdfg.declaration("B").storage_type.allocation_size
    assert a_size is not None and b_size is not None
    if symbolic_shapes:
        assert "_s" in a_size
    else:
        assert a_size == "1600"
        # A strided view spans up to its last element: (4 - 1) * 6 + (3 - 1) * 2 + 1 floats.
        assert b_size == "92"


def test_mixed_arguments():
    @native
    def mixed_func(N, A):
        pass

    # Trigger build
    A_arr = np.zeros(10, dtype=np.float32)
    compiled = mixed_func.compile(10, A_arr)
    sdfg = mixed_func.last_sdfg

    assert isinstance(sdfg, docc.sdfg.StructuredSDFG)


def test_invalid_annotation():
    # This test is less relevant now as we don't check annotations,
    # but we can check if passing an unsupported type raises error
    @native
    def invalid_type(a):
        pass

    with pytest.raises(ValueError, match="Unsupported argument type"):
        invalid_type.compile("string")  # str is not supported yet


def test_pass_options():
    # `A @ B` lowers to a GEMM library node. Forcing BLAS expansion replaces it
    # with explicit loop nests: an init nest (i, j) plus a matmul nest (i, j, k) and a writeback nest,
    # so loop analysis should report 7 loops in total.
    @native(target="sequential", **{"library_node_expansion.force_expand": True})
    def matmul_op(a, b):
        return a @ b

    a = np.random.rand(8, 8)
    b = np.random.rand(8, 8)
    res = matmul_op(a, b)
    assert np.allclose(res, a @ b)

    sdfg = matmul_op.last_sdfg
    assert isinstance(sdfg, docc.sdfg.StructuredSDFG)

    analysis = docc.sdfg.AnalysisManager(sdfg)
    loop_analysis = analysis.loop_analysis()

    loops = loop_analysis.loops()
    assert len(loops) == 7

    # Two outermost nests: init (2 loops) + matmul (3 loops) + writeback (2 loops).
    outermost = loop_analysis.outermost_loops()
    assert len(outermost) == 3
    total_loops = sum(loop_analysis.loop_info(loop).num_loops for loop in outermost)
    assert total_loops == 7


def test_symbolic_shapes_default():
    # symbolic_shapes defaults to True: array dimensions become `_s{i}` symbol
    # arguments on the SDFG.
    @native
    def add(a, b):
        return a + b

    a = np.zeros((4, 8), dtype=np.float64)
    b = np.zeros((4, 8), dtype=np.float64)
    add.compile(a, b)
    sdfg = add.last_sdfg

    assert isinstance(sdfg, docc.sdfg.StructuredSDFG)
    assert add.options.symbolic_shapes is True
    shape_args = [name for name in sdfg.arguments if name.startswith("_s")]
    assert shape_args, "expected symbolic shape arguments in symbolic mode"


def test_symbolic_shapes_disabled_no_symbols():
    # symbolic_shapes=False bakes the concrete integer sizes into the SDFG, so
    # no `_s{i}` symbol arguments are emitted.
    @native(symbolic_shapes=False)
    def add(a, b):
        return a + b

    a = np.zeros((4, 8), dtype=np.float64)
    b = np.zeros((4, 8), dtype=np.float64)
    add.compile(a, b)
    sdfg = add.last_sdfg

    assert isinstance(sdfg, docc.sdfg.StructuredSDFG)
    assert add.options.symbolic_shapes is False
    shape_args = [name for name in sdfg.arguments if name.startswith("_s")]
    assert not shape_args, "concrete mode must not emit symbolic shape arguments"


def test_symbolic_shapes_disabled_runtime():
    # Concrete-shape kernels still compile and execute correctly.
    @native(symbolic_shapes=False)
    def add(a, b):
        return a + b

    a = np.random.rand(4, 8)
    b = np.random.rand(4, 8)
    res = add(a, b)
    assert np.allclose(res, a + b)


def test_symbolic_shapes_disabled_no_cache_alias():
    # With concrete shapes baked in, calls with different sizes must not alias to
    # the same cached binary.
    @native(symbolic_shapes=False)
    def add(a, b):
        return a + b

    a1 = np.random.rand(4, 8)
    b1 = np.random.rand(4, 8)
    res1 = add(a1, b1)
    assert np.allclose(res1, a1 + b1)

    a2 = np.random.rand(16, 32)
    b2 = np.random.rand(16, 32)
    res2 = add(a2, b2)
    assert np.allclose(res2, a2 + b2)


def test_symbolic_shapes_target_default(monkeypatch):
    from docc.compiler import DoccOptions

    monkeypatch.setattr(
        "docc.compiler.docc_program.target_default_symbolic_shapes",
        lambda target: False,
    )
    assert DoccOptions().symbolic_shapes is False
    assert DoccOptions(symbolic_shapes=True).symbolic_shapes is True


@pytest.mark.parametrize("fuse_fma", [None, False])
def test_fuse_fma_unset_takes_target_default(fuse_fma):
    # Unset, the compiler resolves fuse_fma to the target's default, which fuses.
    @native(target="sequential", fuse_fma=fuse_fma)
    def axpy(x, y):
        return 2.0 * x + y

    x, y = np.random.rand(16), np.random.rand(16)
    assert np.allclose(axpy(x, y), 2.0 * x + y)
    assert axpy.options.fuse_fma is fuse_fma
    sdfg = axpy.last_sdfg
    assert sdfg is not None
    folder = sdfg.metadata("output_dir")
    code = "".join(
        open(path).read()
        for path in glob.glob(os.path.join(folder, "**", "*.cpp"), recursive=True)
    )
    assert ("fma(" in code) == (fuse_fma is None)

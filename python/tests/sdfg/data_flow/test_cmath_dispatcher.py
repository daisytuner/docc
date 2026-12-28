"""Correctness tests for the CMath dispatcher on functions whose signature
deviates from ``T f(T, ...)``:

* ``frexp`` / ``modf`` produce a second result through a pointer argument,
  exposed as an extra output connector (``_exp`` / ``_ipart``).
* ``ldexp`` / ``scalbn`` / ``scalbln`` take an integer exponent on ``_in2``.
"""

import numpy as np
import pytest

from docc.sdfg import (
    CMathFunction,
    Pointer,
    PrimitiveType,
    Scalar,
    StructuredSDFGBuilder,
)
from docc.compiler.compiled_sdfg import CompiledSDFG

N = 64

_DTYPES = {
    np.float32: PrimitiveType.Float,
    np.float64: PrimitiveType.Double,
}
_DTYPE_PARAMS = pytest.mark.parametrize(
    "dtype", [np.float32, np.float64], ids=["float", "double"]
)


def _compile(sdfg, output_dir):
    sdfg.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    lib_path = sdfg._compile(str(output_dir), "sequential")
    return CompiledSDFG(lib_path, sdfg)


def _build(name, function, dtype, inputs, outputs):
    """Build ``for i in [0, N): outputs[i] = function(inputs[i])``.

    ``inputs`` / ``outputs`` are lists of ``(container, connector, primitive)``.
    """
    builder = StructuredSDFGBuilder(name)
    prim = _DTYPES[dtype]
    for container, _, p in inputs + outputs:
        builder.add_container(container, Pointer(Scalar(p)), is_argument=True)
    builder.add_container("i", Scalar(PrimitiveType.Int64))

    builder.begin_map("i", "0", str(N), "1")
    blk = builder.add_block()
    node = builder.add_cmath(blk, function, prim)
    for container, conn, _ in inputs:
        builder.add_memlet(blk, builder.add_access(blk, container), "", node, conn, "i")
    for container, conn, _ in outputs:
        builder.add_memlet(blk, node, conn, builder.add_access(blk, container), "", "i")
    builder.end_map()

    return builder.move()


def _values(dtype):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(N) * 100.0).astype(dtype)
    x[:6] = [0.0, -0.0, 1.0, -1.0, 0.5, -2.75]
    return x


@_DTYPE_PARAMS
def test_frexp(dtype, tmp_path):
    prim = _DTYPES[dtype]
    sdfg = _build(
        "cmath_frexp",
        CMathFunction.frexp,
        dtype,
        inputs=[("X", "_in1", prim)],
        outputs=[("M", "_out", prim), ("E", "_exp", PrimitiveType.Int32)],
    )
    compiled = _compile(sdfg, tmp_path / "frexp")

    x = _values(dtype)
    m = np.zeros(N, dtype=dtype)
    e = np.zeros(N, dtype=np.int32)
    compiled(x, m, e)

    ref_m, ref_e = np.frexp(x)
    np.testing.assert_array_equal(m, ref_m)
    np.testing.assert_array_equal(e, ref_e)
    np.testing.assert_array_equal(np.ldexp(m, e), x)


@_DTYPE_PARAMS
def test_modf(dtype, tmp_path):
    prim = _DTYPES[dtype]
    sdfg = _build(
        "cmath_modf",
        CMathFunction.modf,
        dtype,
        inputs=[("X", "_in1", prim)],
        outputs=[("F", "_out", prim), ("I", "_ipart", prim)],
    )
    compiled = _compile(sdfg, tmp_path / "modf")

    x = _values(dtype)
    f = np.zeros(N, dtype=dtype)
    ip = np.zeros(N, dtype=dtype)
    compiled(x, f, ip)

    ref_f, ref_i = np.modf(x)
    np.testing.assert_array_equal(f, ref_f)
    np.testing.assert_array_equal(ip, ref_i)
    np.testing.assert_array_equal(np.signbit(f), np.signbit(ref_f))


@pytest.mark.parametrize(
    "function",
    [CMathFunction.ldexp, CMathFunction.scalbn, CMathFunction.scalbln],
    ids=["ldexp", "scalbn", "scalbln"],
)
@_DTYPE_PARAMS
def test_integer_exponent(function, dtype, tmp_path):
    prim = _DTYPES[dtype]
    sdfg = _build(
        f"cmath_{function.name}",
        function,
        dtype,
        inputs=[("X", "_in1", prim), ("E", "_in2", PrimitiveType.Int32)],
        outputs=[("Y", "_out", prim)],
    )
    compiled = _compile(sdfg, tmp_path / "exp")

    rng = np.random.default_rng(1)
    x = _values(dtype) / 100.0
    e = rng.integers(-20, 21, size=N).astype(np.int32)
    y = np.zeros(N, dtype=dtype)
    compiled(x, e, y)

    np.testing.assert_array_equal(y, np.ldexp(x, e))

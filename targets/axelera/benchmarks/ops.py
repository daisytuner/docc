"""The benchmark's cases: each an op at a Qwen3-0.6B shape, as Axelera's hand-written AxScript op and as docc compiles
the same NumPy program, both against float64. (No ``from __future__ import annotations``: TVMScript reads the
modules' annotations as expressions.)

Each case returns rows of (implementation, cores, us, error in float18 roundings of the largest result). Axelera's ops
run on one core, as their multi-core variants are separate ops; docc's programs on one and on two, as the profiler
reports nothing on four.
"""

from types import SimpleNamespace

import numpy as np
from harness import PWORD, docc_module, profile, roundings, sdk_root, torch_module

EPS = 1e-6
DOCC_CORES = (1, 2)


def _rng(seed=0):
    return np.random.default_rng(seed)


def _axelera():
    """AxScript and the SDK's ops the cases call, imported once the SDK is on the path."""
    sdk_root()
    import axelera.compiler.alto.script as A
    from axelera.compiler.alto.compiler.op_registry import BufferInfo
    from model_axscript.llm import luts
    from model_axscript.llm.ops import (
        layer_norm_dpu_reduce,
        quantize,
        quantized_matmul_activation,
        rms_norm_dpu_reduce,
    )

    return SimpleNamespace(
        A=A,
        BufferInfo=BufferInfo,
        lut_table=luts.generate_lut_table,
        pack_norm_consts=rms_norm_dpu_reduce.pack_norm_consts,
        rms_norm=rms_norm_dpu_reduce.rms_norm_dpu_reduce,
        layer_norm=layer_norm_dpu_reduce.layer_norm_dpu_reduce,
        quantize=quantize.quantize,
        quantized_matmul=quantized_matmul_activation.quantized_matmul_activation,
    )


def _docc_rows(name, fn, args, expected, **options):
    rows = []
    for cores in DOCC_CORES:
        module = docc_module(fn, *args, cores=cores, **options)
        values = dict(
            zip([n for n, role, _, _ in module.arguments if role == "in"], args)
        )
        timing = module.profile(**values)
        rows.append(
            (
                name,
                module.cores,
                timing.us,
                roundings(timing.outputs[0], expected),
                module.traffic,
            )
        )
    return rows


def _rms_norm(x, w):
    return x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6) * w


def rms_norm(rows=128, dim=1024):
    """RMSNorm over Qwen3-0.6B's hidden size. Axelera's inv-sqrt LUT is fit over the range of mean(x^2) + eps the
    operands span, as calibration records it; docc's tables cover every float18."""
    ax = _axelera()
    A = ax.A
    rng = _rng()
    x = rng.standard_normal((rows, dim)).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal(dim)).astype(np.float32)
    x64 = x.astype(np.float64)
    expected = x64 / np.sqrt((x64**2).mean(1, keepdims=True) + EPS) * w
    mean_square = (x64**2).mean(1) + EPS
    lut = ax.lut_table(
        "inv_sqrt", float(mean_square.min()), float(mean_square.max()), 2
    )
    consts = ax.pack_norm_consts(lut, (dim,), EPS).numpy()
    weight = w.reshape(dim // PWORD, PWORD)

    @A.ir_module
    class Module:
        @A.prim_func
        def main(x_in: A.Buffer((rows, dim // PWORD), "float32x64", scope=A.DDR)):
            out = ax.rms_norm(
                x_in,
                A.alloc_constant(consts, dtype="float32x64"),
                normalized_shape=(dim,),
                weight_buffer=A.alloc_constant(weight, dtype="float32x64"),
                invsqrt_method="additive",
            )
            A.evaluate(A.output(out))

    timing = profile(Module, [x.reshape(rows, dim // PWORD, PWORD)])
    axelera = (
        "axelera rms_norm_dpu_reduce",
        1,
        timing.us,
        roundings(timing.outputs[0].reshape(rows, dim), expected),
        None,
    )
    return [axelera, *_docc_rows("docc", _rms_norm, (x, w), expected)]


def _layer_norm(x, w, b):
    mean = np.mean(x, axis=1, keepdims=True)
    centered = x - mean
    return (
        centered
        / np.sqrt(np.mean(centered * centered, axis=1, keepdims=True) + 1e-6)
        * w
        + b
    )


def layer_norm(rows=128, dim=1024):
    """LayerNorm over Qwen3-0.6B's hidden size. Axelera's one-pass variance, E[x^2] - mean^2, is fit like RMSNorm's
    LUT over the variances the operands span; docc computes the two-pass variance of the program.
    """
    ax = _axelera()
    A = ax.A
    rng = _rng(1)
    x = rng.standard_normal((rows, dim)).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal(dim)).astype(np.float32)
    b = (0.1 * rng.standard_normal(dim)).astype(np.float32)
    x64 = x.astype(np.float64)
    variance = x64.var(1, keepdims=True) + EPS
    expected = (x64 - x64.mean(1, keepdims=True)) / np.sqrt(variance) * w + b
    lut = ax.lut_table(
        "inv_sqrt", float(variance.min()), float(variance.max()), 2
    ).reshape(-1, PWORD)
    eps = np.full((1, PWORD), EPS, np.float32)
    blocks = dim // PWORD

    @A.ir_module
    class Module:
        @A.prim_func
        def main(x_in: A.Buffer((rows, blocks), "float32x64", scope=A.DDR)):
            out = ax.layer_norm(
                x_in,
                A.alloc_constant(
                    np.ascontiguousarray(lut, np.float32), dtype="float32x64"
                ),
                A.alloc_constant(eps, dtype="float32x64"),
                normalized_shape=(dim,),
                weight_buffer=A.alloc_constant(
                    w.reshape(blocks, PWORD), dtype="float32x64"
                ),
                bias_buffer=A.alloc_constant(
                    b.reshape(blocks, PWORD), dtype="float32x64"
                ),
            )
            A.evaluate(A.output(out))

    timing = profile(Module, [x.reshape(rows, blocks, PWORD)])
    axelera = (
        "axelera layer_norm_dpu_reduce",
        1,
        timing.us,
        roundings(timing.outputs[0].reshape(rows, dim), expected),
        None,
    )
    return [axelera, *_docc_rows("docc", _layer_norm, (x, w, b), expected)]


def _linear(x, w):
    return x @ w


def _torch_linear_rows(name, x, w, expected, precision):
    """Rows of nn.Linear computing x @ w through docc's PyTorch frontend, its weight prepared on the host as the
    ``precision``'s int8 slices, as Axelera's weights are quantized offline."""
    import torch
    from docc.axelera.prepared_weights import ozaki_slices, prepare

    k, n = w.shape
    model = torch.nn.Linear(k, n, bias=False).eval()
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(w).t())
    scales, slices = prepare(torch.from_numpy(w), ozaki_slices(precision))
    rows = []
    for cores in DOCC_CORES:
        module = torch_module(
            model, torch.from_numpy(x), cores=cores, contraction_precision=precision
        )
        values = {}
        for argument, role, _, _ in module.arguments:
            if role != "in":
                continue
            if argument.endswith("_ozaki_scales"):
                values[argument] = scales.numpy()
            elif "_ozaki_slice" in argument:
                values[argument] = slices[
                    int(argument.rsplit("_ozaki_slice", 1)[1])
                ].numpy()
            else:
                values[argument] = x
        timing = module.profile(**values)
        rows.append(
            (
                name,
                module.cores,
                timing.us,
                roundings(timing.outputs[0], expected),
                module.traffic,
            )
        )
    return rows


def linear(rows=128, k=512, n=512):
    """A projection x @ w, at half Qwen3-0.6B's hidden size: at 1024 x 1024, docc's float weights overflow L1 on one
    and two cores (OPEN_ISSUES). Axelera's LLMs quantize the activations to int8 with a
    calibrated per-tensor scale and the weights offline per output channel, then multiply on the MVM once and
    dequantize in the same datapath. docc's NumPy program takes w as an argument and slices both operands on the
    device on every call: by default into two int8 slices each (Ozaki, three MVM products, about float18), or with
    contraction_precision="int8" into one, with scales per row and column computed on the device. docc's PyTorch
    frontend instead slices nn.Linear's weight on the host once, as Axelera's are quantized offline, into two slices
    (ozaki1:2) or one (ozaki1:1, int8), and slices only the activations on the device.
    """
    ax = _axelera()
    A = ax.A
    rng = _rng(2)
    x = rng.standard_normal((rows, k)).astype(np.float32)
    w = (rng.standard_normal((k, n)) / np.sqrt(k)).astype(np.float32)
    expected = x.astype(np.float64) @ w.astype(np.float64)

    x_scale = 127.0 / np.abs(x).max()
    w_scale = np.abs(w).max(axis=0) / 127.0
    w_q = np.clip(np.rint(w / w_scale), -127, 127).astype(np.int8)
    k_blocks, n_blocks = k // PWORD, n // PWORD
    # NK layout: (N_BLOCKS, K, PWORD), the PWORD packing N.
    b_nk = np.ascontiguousarray(w_q.reshape(k, n_blocks, PWORD).transpose(1, 0, 2))
    qparams = np.zeros((2 * k_blocks, PWORD), np.float32)
    qparams[0::2] = x_scale
    dequant = np.zeros((1, 2 * n_blocks, PWORD), np.float32)
    dequant[0, 1::2] = (w_scale / x_scale).reshape(n_blocks, PWORD)

    @A.ir_module
    class Module:
        @A.prim_func
        def main(x_in: A.Buffer((rows, k_blocks), "float32x64", scope=A.DDR)):
            x_q = ax.quantize(x_in, A.alloc_constant(qparams, dtype="float32x64"))
            out = ax.quantized_matmul(
                x_q,
                A.alloc_constant(b_nk, dtype="int8x64"),
                A.alloc_constant(dequant, dtype="float32x64"),
                output=ax.BufferInfo(dtype="float32x64"),
            )
            A.evaluate(A.output(out))

    timing = profile(Module, [x.reshape(rows, k_blocks, PWORD)])
    axelera = (
        "axelera quantize + quantized_matmul_activation",
        1,
        timing.us,
        roundings(timing.outputs[0].reshape(rows, n), expected),
        None,
    )
    return [
        axelera,
        *_docc_rows("docc ozaki1:2", _linear, (x, w), expected),
        *_docc_rows(
            "docc int8", _linear, (x, w), expected, contraction_precision="int8"
        ),
    ]


def linear_prepared(rows=128, k=512, n=512):
    """linear's projection through docc's PyTorch frontend, its weight sliced on the host once (see linear), compared
    with linear's Axelera op. A case of its own, so that it can run in a process of its own: profiling these modules
    after several others in one process sometimes collects no stats."""
    rng = _rng(2)
    x = rng.standard_normal((rows, k)).astype(np.float32)
    w = (rng.standard_normal((k, n)) / np.sqrt(k)).astype(np.float32)
    expected = x.astype(np.float64) @ w.astype(np.float64)
    return [
        *_torch_linear_rows(
            "docc torch, prepared ozaki1:2", x, w, expected, "ozaki1:2"
        ),
        *_torch_linear_rows(
            "docc torch, prepared ozaki1:1 (int8)", x, w, expected, "ozaki1:1"
        ),
    ]


CASES = {
    "rms_norm": rms_norm,
    "layer_norm": layer_norm,
    "linear": linear,
    "linear_prepared": linear_prepared,
}
# Cases without an Axelera op of their own, compared with another case's.
REFERENCE = {"linear_prepared": "linear"}

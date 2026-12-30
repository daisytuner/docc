"""Hugging Face checkpoints with fine-grained FP8 weights, such as Qwen3-0.6B-FP8, kept in FP8 on a host without a GPU.

Without a GPU, Transformers dequantizes such checkpoints to bfloat16 when loading them, so that a program compiled from
the model no longer knows its weights' precision: docc would slice them as bfloat16 (two Ozaki slices), although their
values carry the precision of FP8, which one slice covers (see ``prepared_weights.ozaki_slices``). :func:`from_pretrained`
loads such a checkpoint with its weights in FP8 instead, and the FP8 linear layers, whose kernels need a GPU, compute on
the CPU as a linear layer of their weight dequantized to float32: the weight's values times its blocks' scales, exactly.
Compiled for Axelera, the host computes the dequantized weights once, as constants, and prepares their one slice.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F


def _dequantized(layer) -> torch.Tensor:
    """The weight of the FP8 linear ``layer`` in float32: each element times the scale of its block."""
    weight = layer.weight.to(torch.float32)
    scales = layer.weight_scale_inv.to(torch.float32)
    if layer.block_size is None:
        return weight * scales
    rows, columns = weight.shape
    block_rows, block_columns = layer.block_size
    scales = scales.repeat_interleave(block_rows, dim=0)[:rows]
    scales = scales.repeat_interleave(block_columns, dim=1)[:, :columns]
    return weight * scales


def _install_cpu_forward() -> None:
    from transformers.integrations import finegrained_fp8

    linear = finegrained_fp8.FP8Linear
    if getattr(linear, "_docc_cpu_forward", False):
        return
    forward = linear.forward

    def cpu_forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.element_size() > 1 or self.weight.device.type != "cpu":
            return forward(self, x)
        bias = None if self.bias is None else self.bias.to(torch.float32)
        return F.linear(x.to(torch.float32), _dequantized(self), bias).to(x.dtype)

    linear.forward = cpu_forward
    linear._docc_cpu_forward = True


@contextmanager
def _keep_fp8():
    """Loading FP8 checkpoints keeps their FP8 weights, which Transformers dequantizes without a GPU otherwise."""
    from transformers.quantizers import quantizer_finegrained_fp8

    quantizer = quantizer_finegrained_fp8.FineGrainedFP8HfQuantizer
    validate = quantizer.validate_environment

    def validate_environment(self, *args, **kwargs):
        if not torch.cuda.is_available():
            return
        return validate(self, *args, **kwargs)

    quantizer.validate_environment = validate_environment
    try:
        yield
    finally:
        quantizer.validate_environment = validate


def from_pretrained(model_class, *args, **kwargs):
    """``model_class.from_pretrained(*args, **kwargs)`` of a fine-grained FP8 checkpoint, its weights kept in FP8 and
    its FP8 linear layers computing on the CPU (see the module docstring)."""
    _install_cpu_forward()
    with _keep_fp8():
        return model_class.from_pretrained(*args, **kwargs)

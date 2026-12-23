"""Single neural-network layers in PyTorch, compiled for Axelera through torch.compile: each must compute what PyTorch
does within a budget of float18 roundings (2^-11) of its largest result. Layers on the MVM take the matmul's budget
(MATMUL_ROUNDINGS); the others the error measured on a Metis card with about half again as margin, which the ops'
budgets (tests/ops) explain: a copy rounds its float32 input once, softmax and the norms add exp2's, the reciprocal's
and rsqrt's 2 to 2.5 roundings to their sums', and tanh errs absolutely by up to about 4.
"""

import pytest
import torch
from axelera_testing import MATMUL_ROUNDINGS, not_production_grade, not_yet
from traffic_testing import Traffic

from models.torch_testing import assert_close, compiled


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _Rotary(torch.nn.Module):
    """Rotary embeddings as Llama and Qwen apply them to 4 heads of 64: each head's halves swap places."""

    def forward(self, q, cos, sin):
        q = q.view(128, 4, 64).transpose(0, 1)
        return q * cos + _rotate_half(q) * sin


def _rotary_inputs():
    angles = torch.randn(128, 32)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1)
    return torch.randn(128, 256), cos, sin


class _HeadMerge(torch.nn.Module):
    """Heads [4][128][64] merged into tokens [128][256]: written in rows of 64 and read in rows of 256."""

    def forward(self, o):
        return o.transpose(0, 1).reshape(128, 256) * 2.0


class _Attention(torch.nn.Module):
    """Multi-head attention: views split the projections into heads, a transpose merges them back."""

    def __init__(self, dim=256, heads=4):
        super().__init__()
        self.heads = heads
        self.wq, self.wk, self.wv, self.wo = (
            torch.nn.Linear(dim, dim, bias=False) for _ in range(4)
        )

    def forward(self, x):
        tokens, dim = x.shape

        def split(t):
            return t.view(tokens, self.heads, dim // self.heads).transpose(0, 1)

        q, k, v = split(self.wq(x)), split(self.wk(x)), split(self.wv(x))
        scale = (dim // self.heads) ** -0.5
        p = torch.softmax((q @ k.transpose(-1, -2)) * scale, dim=-1)
        return self.wo((p @ v).transpose(0, 1).reshape(tokens, dim))


class _ScaleAndMask(torch.nn.Module):
    """Attention scores of every head scaled and masked by one mask, which the heads share."""

    def forward(self, scores, mask):
        return scores * 0.125 + mask


class _RowSum(torch.nn.Module):
    def forward(self, x):
        return x.sum(dim=1)


def _randn(*shape):
    return lambda: (torch.randn(*shape),)


def _layer(
    name, make, inputs, budget=None, cores=None, lacks=None, slow=False, traffic=None
):
    marks = [not_yet(lacks)] if lacks else []
    if slow:
        marks.append(not_production_grade("compiles and runs for minutes"))
    return pytest.param(make, inputs, budget, cores, traffic, id=name, marks=marks)


# Heads [3][64][128] split over no core count of 2 or 8, so each core takes rows of every head.
_HEADS = _randn(3, 64, 128)

_LAYERS = [
    _layer(
        "relu",
        torch.nn.ReLU,
        _randn(128, 128),
        budget=1,
        traffic=Traffic(
            bound_ddr=131072, bound_l1=131072, planned=131072, ddr=131072, l1=131072
        ),
    ),
    _layer(
        "sigmoid",
        torch.nn.Sigmoid,
        _randn(128, 128),
        budget=3,
        traffic=Traffic(
            bound_ddr=131072, bound_l1=131072, planned=131072, ddr=131072, l1=131072
        ),
    ),
    _layer(
        "tanh",
        torch.nn.Tanh,
        _randn(128, 128),
        budget=6,
        traffic=Traffic(
            bound_ddr=131072, bound_l1=131072, planned=131072, ddr=131072, l1=131072
        ),
    ),
    _layer("gelu", torch.nn.GELU, _randn(128, 128), lacks="the DPU has no erf"),
    _layer(
        "gelu_tanh",
        lambda: torch.nn.GELU(approximate="tanh"),
        _randn(128, 128),
        budget=3,
        traffic=Traffic(
            bound_ddr=131072, bound_l1=131072, planned=131072, ddr=131072, l1=131072
        ),
    ),
    _layer(
        "softmax",
        lambda: torch.nn.Softmax(dim=-1),
        _randn(128, 128),
        budget=5,
        traffic=Traffic(
            bound_ddr=131072, bound_l1=131072, planned=131072, ddr=131072, l1=131072
        ),
    ),
    # One token's logits, as a decode step's router or attention computes them: one row. Without a map over rows no
    # row program forms, so max, sum and normalization each read the row: 2.5 x the bound.
    _layer(
        "softmax_one_row",
        lambda: torch.nn.Softmax(dim=-1),
        _randn(1, 128),
        budget=5,
        traffic=Traffic(bound_ddr=1024, bound_l1=1024, planned=2048, ddr=2560, l1=2560),
    ),
    _layer(
        "layer_norm",
        lambda: torch.nn.LayerNorm(128),
        _randn(128, 128),
        budget=4,
        traffic=Traffic(
            bound_ddr=132096, bound_l1=132096, planned=135168, ddr=135168, l1=135168
        ),
    ),
    _layer(
        "rms_norm",
        lambda: torch.nn.RMSNorm(128, eps=1e-6),
        _randn(128, 128),
        budget=4,
        traffic=Traffic(
            bound_ddr=131584, bound_l1=131584, planned=133120, ddr=133120, l1=133120
        ),
    ),
    # Per head, as Qwen3 normalizes queries and keys: 32 heads of each token give rows of fewer elements than a PWORD,
    # which the normal form coalesces into one row per head and token (normal_form::RowCollapsePass).
    _layer(
        "rms_norm_per_head",
        lambda: torch.nn.RMSNorm(128, eps=1e-6),
        _randn(64, 32, 128),
        budget=4,
        traffic=Traffic(
            bound_ddr=2097664,
            bound_l1=2097664,
            planned=2099200,
            ddr=2099200,
            l1=2099200,
        ),
    ),
    _layer(
        "row_sum",
        _RowSum,
        _randn(128, 256),
        budget=2,
        # Results per row are stored a PWORD each, of which the host reads lane 0: 64 times the output's bytes.
        traffic=Traffic(
            bound_ddr=131584, bound_l1=131584, planned=163840, ddr=163840, l1=163840
        ),
    ),
    _layer(
        "linear",
        lambda: torch.nn.Linear(128, 128, bias=False),
        _randn(128, 128),
        budget=MATMUL_ROUNDINGS,
        traffic=Traffic(
            bound_ddr=164352, bound_l1=164352, planned=264192, ddr=264192, l1=264192
        ),
    ),
    _layer(
        "linear_bias",
        lambda: torch.nn.Linear(128, 128),
        _randn(128, 128),
        budget=MATMUL_ROUNDINGS + 1,
        traffic=Traffic(
            bound_ddr=164864, bound_l1=164864, planned=266240, ddr=266240, l1=266240
        ),
    ),
    _layer(
        "head_merge",
        _HeadMerge,
        _randn(4, 128, 64),
        budget=1,
        traffic=Traffic(
            bound_ddr=262144, bound_l1=262144, planned=524288, ddr=262144, l1=524288
        ),
    ),
    _layer(
        "rotary_embedding",
        _Rotary,
        _rotary_inputs,
        budget=3,
        traffic=Traffic(
            bound_ddr=327680, bound_l1=327680, planned=1114112, ddr=327680, l1=1572864
        ),
    ),
    _layer(
        "softmax_per_head_2_cores",
        lambda: torch.nn.Softmax(dim=-1),
        _HEADS,
        budget=5,
        cores=2,
        traffic=Traffic(
            bound_ddr=196608, bound_l1=196608, planned=196608, ddr=196608, l1=196608
        ),
    ),
    _layer(
        "softmax_per_head_4_cores",
        lambda: torch.nn.Softmax(dim=-1),
        _HEADS,
        budget=5,
        cores=4,
        traffic=Traffic(
            bound_ddr=196608, bound_l1=196608, planned=196608, ddr=196608, l1=196608
        ),
    ),
    _layer(
        "scale_and_mask_2_cores",
        _ScaleAndMask,
        lambda: (torch.randn(3, 64, 128), torch.randn(64, 128)),
        budget=2,
        cores=2,
        traffic=Traffic(
            bound_ddr=229376, bound_l1=229376, planned=229376, ddr=229376, l1=229376
        ),
    ),
    _layer(
        "scale_and_mask_4_cores",
        _ScaleAndMask,
        lambda: (torch.randn(3, 64, 128), torch.randn(64, 128)),
        budget=2,
        cores=4,
        traffic=Traffic(
            bound_ddr=229376, bound_l1=229376, planned=229376, ddr=229376, l1=229376
        ),
    ),
    _layer(
        "multi_head_attention",
        _Attention,
        _randn(128, 256),
        slow=True,
        traffic=Traffic(
            bound_ddr=1310720,
            bound_l1=1310720,
            planned=1841152,
            ddr=1186816,
            l1=19155968,
        ),
    ),
]


@pytest.mark.parametrize(("make", "inputs", "budget", "cores", "recorded"), _LAYERS)
def test_layer(make, inputs, budget, cores, recorded, traffic):
    model, args = make().eval(), inputs()
    if budget is None:
        # Raises for what the target lacks, as not_yet expects.
        with torch.no_grad():
            compiled(model, cores)(*args)
        pytest.fail("runs, but has no budget measured on a card yet")
    assert_close(model, args, budget, cores)
    traffic.check(recorded)

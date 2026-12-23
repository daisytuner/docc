"""Grouped-query attention multiplies the shared key and value heads without copying them (see
docc.axelera.grouped_attention)."""

import pytest
import torch
from docc.axelera import grouped_attention

from models import qwen2


def _rewritten(model, *inputs):
    """The FX graph torch.compile captures of ``model``, rewritten, and what it computes for ``inputs``."""
    captured = {}

    def backend(gm, example_inputs):
        captured["gm"] = grouped_attention.rewrite(gm)
        return captured["gm"].forward

    result = torch.compile(model, backend=backend)(*inputs)
    return captured["gm"], result


def _repeats(gm) -> int:
    return sum(
        node.target in ("repeat_interleave", torch.repeat_interleave, "expand")
        for node in gm.graph.nodes
    )


def _repeat_kv(x, repeats):
    """Hugging Face's repeat_kv: x.repeat_interleave(repeats, dim=1) as a broadcast copy."""
    b, heads, rows, columns = x.shape
    return (
        x[:, :, None, :, :]
        .expand(b, heads, repeats, rows, columns)
        .reshape(b, heads * repeats, rows, columns)
    )


def test_shared_heads_are_not_copied():
    q, k, v = torch.randn(14, 64, 64), torch.randn(2, 64, 64), torch.randn(2, 64, 64)
    mask = qwen2.causal_mask(64)
    model = qwen2.Sdpa().eval()
    gm, result = _rewritten(model, q, k, v, mask)
    assert _repeats(gm) == 0
    torch.testing.assert_close(result, model(q, k, v, mask))


@pytest.mark.parametrize(
    "expanded", [False, True], ids=["repeat_interleave", "repeat_kv"]
)
@pytest.mark.parametrize("transposed", [False, True])
def test_batched_heads_are_grouped(transposed, expanded):
    # (batch, heads, rows, columns), as Hugging Face's attention lays out its heads.
    def product(a, x):
        repeated = _repeat_kv(x, 3) if expanded else x.repeat_interleave(3, dim=1)
        return a @ (repeated.transpose(-1, -2) if transposed else repeated)

    a = torch.randn(2, 6, 8, 16)
    x = torch.randn(2, 2, 8, 16) if transposed else torch.randn(2, 2, 16, 8)
    gm, result = _rewritten(product, a, x)
    assert _repeats(gm) == 0
    torch.testing.assert_close(result, product(a, x))


def test_other_repeats_are_kept():
    # Repeated along the rows, the copy is no grouping of heads.
    def product(a, x):
        return a @ x.repeat_interleave(2, dim=1)

    a, x = torch.randn(4, 8, 16), torch.randn(4, 8, 8)
    gm, result = _rewritten(product, a, x)
    assert _repeats(gm) == 1
    torch.testing.assert_close(result, product(a, x))

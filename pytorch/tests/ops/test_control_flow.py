import torch
import torch.nn as nn
from torch._higher_order_ops.scan import scan

from tests import check

# --- scan ---


def test_scan_carries_and_stacks(target: str) -> None:
    class CumulativeNet(nn.Module):
        def forward(self, init: torch.Tensor, xs: torch.Tensor):
            def step(carry, x):
                return carry + x, carry * 2.0

            return scan(step, init, xs)

    check(CumulativeNet(), torch.randn(4), torch.randn(3, 4), target=target)


def test_scan_views_of_the_slices(target: str) -> None:
    """The body's views of an iteration's slice, here a transpose, start at the slice."""

    class LayersNet(nn.Module):
        def forward(self, x: torch.Tensor, up: torch.Tensor, down: torch.Tensor):
            def step(h, weights):
                u, d = weights
                return h + torch.relu(h @ u.T) @ d.T, h.sum(0)

            return scan(step, x, (up, down))

    check(
        LayersNet(),
        torch.randn(8, 16),
        torch.randn(3, 32, 16) * 0.1,
        torch.randn(3, 16, 32) * 0.1,
        target=target,
    )


def test_scan_reads_additional_inputs_whole(target: str) -> None:
    class ScaledNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.randn(4), requires_grad=False)

        def forward(self, init: torch.Tensor, xs: torch.Tensor):
            def step(carry, x):
                return carry * self.scale + x, carry - x

            return scan(step, init, xs)

    check(ScaledNet(), torch.randn(4), torch.randn(5, 4), target=target)


def test_scan_reads_a_cache_updated_in_place_after(target: str) -> None:
    """A scan over a cache's layers reads it, through a view, and the program then writes the scan's rows into it in
    place, as a decoder's KV cache: the update writes into the cache's own container."""

    class ScanThenUpdateNet(nn.Module):
        def forward(self, position, cache, x):
            def body(h, xs):
                (layer,) = xs
                return h + layer.sum(dim=(0, 1)).view(1, -1), (h * 2.0,)

            h, (rows,) = scan(body, x, (cache,))
            cache.index_copy_(2, position, rows.view(2, 1, 1, 8))
            return h

    model = ScanThenUpdateNet()
    cache, x, position = torch.randn(2, 1, 16, 8), torch.randn(1, 8), torch.tensor([3])
    expected_cache = cache.clone()
    sdfgs = []
    options = {"target": target, "on_compile": lambda info: sdfgs.append(info["sdfg"])}
    program = torch.compile(model, backend="docc", dynamic=False, options=options)
    with torch.no_grad():
        expected = model(position, expected_cache, x)
        actual = program(position, cache, x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(cache, expected_cache)
    (sdfg,) = sdfgs
    assert '"index_put' not in sdfg.to_json()

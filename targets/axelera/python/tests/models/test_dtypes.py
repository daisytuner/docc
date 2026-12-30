"""Torch programs of half-precision checkpoints on the device: the SDFG keeps their types until expansion widens them
to Float, and they return their own dtype."""

import pytest
import torch

from models.torch_testing import compiled

DTYPES = [torch.float16, torch.bfloat16]


def _assert_close(model: torch.nn.Module, x: torch.Tensor) -> None:
    with torch.no_grad():
        actual = compiled(model)(x)
        expected = model.float()(x.float())
    assert actual.dtype == x.dtype
    # Rounding the result to the dtype dominates: half an epsilon of it, and a few more of the computation.
    tolerance = 4 * torch.finfo(x.dtype).eps
    assert (actual.float() - expected).abs().max() <= tolerance * expected.abs().max()


class TestHalf:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_linear(self, dtype):
        torch.manual_seed(0)
        model = torch.nn.Linear(128, 128, bias=False).eval().to(dtype)
        _assert_close(model, torch.randn(64, 128).to(dtype))

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_rms_norm(self, dtype):
        torch.manual_seed(0)
        model = torch.nn.RMSNorm(128).eval().to(dtype)
        _assert_close(model, torch.randn(64, 128).to(dtype))

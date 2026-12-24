import torch
import torch.nn as nn

from docc.pytorch import dft
from tests import check


class DFTNet(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return dft(x)


class WindowedDFTNet(nn.Module):
    """Projection, complex packing and DFT as used by causal Fourier attention."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.proj(x).transpose(1, 2)
        z = torch.stack([u, torch.zeros_like(u)], dim=-1)
        return dft(z)[..., 0] * 2.0


def test_dft_reference() -> None:
    x = torch.randn(3, 16, 2)
    expected = torch.view_as_real(torch.fft.fft(torch.view_as_complex(x), dim=-1))
    torch.testing.assert_close(dft(x), expected)


def test_dft_1d(target: str) -> None:
    check(DFTNet(), torch.randn(16, 2), target=target)


def test_dft_batched(target: str) -> None:
    check(DFTNet(), torch.randn(2, 5, 16, 2), target=target)


def test_dft_non_power_of_two(target: str) -> None:
    check(DFTNet(), torch.randn(4, 12, 2), target=target)


def test_dft_in_graph(target: str) -> None:
    check(WindowedDFTNet(), torch.randn(3, 16, 8), target=target)

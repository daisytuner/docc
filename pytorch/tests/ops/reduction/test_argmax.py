import torch
import torch.nn as nn

from tests import check


def test_last_dim(target: str) -> None:
    class ArgMaxLastDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.argmax(input, dim=-1)

    check(ArgMaxLastDimNet(), torch.randn(4, 16), target=target)


def test_dim_0_keepdim(target: str) -> None:
    class ArgMaxDim0KeepdimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.argmax(input, dim=0, keepdim=True)

    check(ArgMaxDim0KeepdimNet(), torch.randn(8, 5), target=target)


def test_vector(target: str) -> None:
    class ArgMaxVectorNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.argmax(input)

    check(ArgMaxVectorNet(), torch.randn(32), target=target)


def test_first_of_equal_maxima(target: str) -> None:
    class ArgMaxTiesNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.argmax(input, dim=1)

    check(
        ArgMaxTiesNet(),
        torch.tensor([[1.0, 3.0, 3.0, 2.0], [5.0, 5.0, 0.0, 5.0]]),
        target=target,
    )

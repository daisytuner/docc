import pytest
import torch
import torch.nn as nn
from torch._dynamo.exc import BackendCompilerFailed

from tests import check


@pytest.mark.parametrize("dim,keepdim", [(-1, False), (0, True), (1, True)])
def test_argmax_axis(target: str, dim: int, keepdim: bool) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.argmax(x, dim=dim, keepdim=keepdim)

    x = torch.tensor([[1.0, 3.0, 3.0, float("nan")], [5.0, 5.0, 0.0, 5.0]])
    check(Net(), x, target=target)


def test_argmax_vector(target: str) -> None:
    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.argmax(x)

    check(Net(), torch.tensor([1, 4, 4, 0], dtype=torch.int32), target=target)


def test_argmax_flattened_multidimensional_rejected(target: str) -> None:
    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.argmax(x)

    with pytest.raises(
        BackendCompilerFailed,
        match="argmax over a flattened 2-D tensor is unsupported",
    ):
        check(Net(), torch.randn(2, 3), target=target)

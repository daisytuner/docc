import torch
import torch.nn as nn
import pytest

from tests import check


@pytest.mark.parametrize("op", [torch.fmax, torch.fmin])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_fmin_fmax(target: str, op, dtype: torch.dtype) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return op(x, y)

    x = torch.tensor([[0, -2, 4], [3, 5, 6]], dtype=dtype)
    if dtype.is_floating_point:
        x[0, 0] = float("nan")
    check(
        Net(), x, torch.tensor([[3, 1, 4]], dtype=dtype), target=target, equal_nan=True
    )


@pytest.mark.parametrize("op", [torch.fmax, torch.fmin])
def test_fmin_fmax_signed_zero(target: str, op) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return op(x, y)

    x = torch.tensor([-0.0, 0.0])
    y = torch.tensor([0.0, -0.0])
    with torch.no_grad():
        result = torch.compile(Net(), backend="docc", options={"target": target})(x, y)
    if target in ("cuda", "rocm"):
        expected = op(x.cuda(), y.cuda()).cpu()
    else:
        expected = op(x, y)
    assert torch.equal(torch.signbit(result), torch.signbit(expected))


@pytest.mark.parametrize("op", [torch.ne, torch.lt, torch.gt, torch.ge])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.uint8])
def test_additional_comparisons(target: str, op, dtype: torch.dtype) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return op(x, y)

    x = torch.tensor([[0, 127, 128, 255], [3, 5, 6, 8]], dtype=dtype)
    y = torch.tensor([[1, 128, 127, 255]], dtype=dtype)
    check(Net(), x, y, target=target)


@pytest.mark.parametrize("op", [torch.ne, torch.lt, torch.gt, torch.ge])
def test_additional_comparison_scalar_nan(target: str, op) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return op(x, 1.0)

    check(Net(), torch.tensor([float("nan"), -1.0, 1.0, 2.0]), target=target)


@pytest.mark.parametrize("op", [torch.ne, torch.lt, torch.le, torch.gt, torch.ge])
def test_comparison_integer_tensor_float_scalar(target: str, op) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return op(x, 1.5)

    check(Net(), torch.tensor([-1, 1, 2], dtype=torch.int32), target=target)


def test_comparison_float_tensor_scalar_precision(target: str) -> None:
    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.eq(x, 16777217.0)

    check(Net(), torch.tensor([16777216.0, 16777218.0]), target=target)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.int32, torch.bool]
)
def test_isnan(target: str, dtype: torch.dtype) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.isnan(x)

    values = (
        [float("nan"), 0.0, -1.0, float("inf")] if dtype.is_floating_point else [0, 1]
    )
    check(Net(), torch.tensor(values, dtype=dtype), target=target)


def test_unsigned_comparison_scalar(target: str) -> None:
    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.lt(x, 128)

    check(Net(), torch.tensor([0, 127, 128, 255], dtype=torch.uint8), target=target)


@pytest.mark.parametrize("op", [torch.bitwise_and, torch.bitwise_or, torch.bitwise_xor])
@pytest.mark.parametrize("scalar", [False, True])
def test_bitwise_ops(target: str, op, scalar: bool) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return op(x, 3 if scalar else y)

    check(
        Net(),
        torch.tensor([[1, 2, 3], [4, 5, 6]]),
        torch.tensor([[3, 5, 7]]),
        target=target,
    )


# --- torch.eq op test ---


def test_eq_tensor_tensor_float(target: str) -> None:
    class EqTensorNet(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.eq(x, y)

    x = torch.tensor([[1.0, 2.0, 3.2], [3.0, 4.0, 3.2]])
    y = torch.tensor([[1.0, 5.0, 3.2], [3.0, 6.0, 3.2]])
    check(EqTensorNet(), x, y, target=target)


def test_eq_tensor_tensor_int(target: str) -> None:
    class EqTensorNet(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.eq(x, y)

    x = torch.tensor([[1, 2, 3], [3, 4, 5]])
    y = torch.tensor([[1, 5, 3], [3, 6, 5]])
    check(EqTensorNet(), x, y, target=target)


def test_eq_tensor_tensor_same_container(target: str) -> None:
    class EqSameTensorNet(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.eq(x, x)

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    check(EqSameTensorNet(), x, target=target)


def test_eq_tensor_scalar_float(target: str) -> None:
    class EqScalarFloatNet(nn.Module):
        def forward(self, x: torch.Tensor, y: float) -> torch.Tensor:
            return torch.eq(x, y)

    x = torch.tensor([[1.0, 2.0, 4.0], [3.0, 2.0, 4.0]])
    check(EqScalarFloatNet(), x, 2.0, target=target)


def test_eq_tensor_scalar_int(target: str) -> None:
    class EqScalarIntNet(nn.Module):
        def forward(self, x: torch.Tensor, y: int) -> torch.Tensor:
            return torch.eq(x, y)

    x = torch.tensor([[1.0, 2.0], [3.0, 2.0]])
    check(EqScalarIntNet(), x, 2, target=target)


def test_eq_tensor_tensor_bool(target: str) -> None:
    class EqTensorBoolNet(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.eq(x, y)

    x = torch.tensor([True, False, True])
    y = torch.tensor([True, True, False])
    check(EqTensorBoolNet(), x, y, target=target)


# --- le ---


def test_le_tensor_tensor_float(target: str) -> None:
    class LeTensorNet(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.le(x, y)

    x = torch.tensor([[1.0, 2.0, 3.2], [3.0, 4.0, 3.2]])
    y = torch.tensor([[1.0, 5.0, 1.2], [3.0, 3.0, 3.2]])
    check(LeTensorNet(), x, y, target=target)


def test_le_tensor_tensor_int(target: str) -> None:
    class LeTensorNet(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.le(x, y)

    x = torch.tensor([[1, 2, 3], [4, 4, 5]])
    y = torch.tensor([[1, 5, 2], [3, 6, 5]])
    check(LeTensorNet(), x, y, target=target)


def test_le_tensor_scalar_float(target: str) -> None:
    class LeScalarFloatNet(nn.Module):
        def forward(self, x: torch.Tensor, y: float) -> torch.Tensor:
            return torch.le(x, y)

    x = torch.tensor([[1.0, 2.0, 4.0], [3.0, 2.0, 4.0]])
    check(LeScalarFloatNet(), x, 2.0, target=target)


def test_le_tensor_scalar_int(target: str) -> None:
    class LeScalarIntNet(nn.Module):
        def forward(self, x: torch.Tensor, y: int) -> torch.Tensor:
            return torch.le(x, y)

    x = torch.tensor([[1.0, 2.0], [3.0, 2.0]])
    check(LeScalarIntNet(), x, 2, target=target)


def test_le_broadcast(target: str) -> None:
    class LeBroadcastNet(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.le(x, y)

    check(
        LeBroadcastNet(),
        *(torch.randn(1, 1, 1, 15), torch.randn(1, 1, 15, 1)),
        target=target
    )


def test_maximum_broadcast(target: str) -> None:
    class MaximumBroadcastNet(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.maximum(x, y)

    check(MaximumBroadcastNet(), torch.randn(3, 4), torch.randn(1, 4), target=target)


def test_minimum_broadcast(target: str) -> None:
    class MinimumBroadcastNet(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.minimum(x, y)

    check(MinimumBroadcastNet(), torch.randn(3, 4), torch.randn(1, 4), target=target)

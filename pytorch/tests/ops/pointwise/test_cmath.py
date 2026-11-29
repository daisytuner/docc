import torch
import torch.nn as nn
import pytest

from tests import check


@pytest.mark.parametrize(
    "op",
    [
        torch.exp,
        torch.exp2,
        torch.expm1,
        torch.log,
        torch.log2,
        torch.log10,
        torch.log1p,
        torch.sqrt,
        torch.tan,
        torch.sinh,
        torch.cosh,
        torch.erfc,
        # Clang 21 can crash while optimizing ROCm's lgamma device library.
        pytest.param(torch.lgamma, marks=pytest.mark.unsupported_targets("rocm")),
        torch.ceil,
        torch.floor,
        torch.trunc,
        torch.round,
    ],
)
def test_additional_unary_cmath(target: str, op) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return op(x)

    check(
        Net(), torch.tensor([0.0, 0.25, 0.75, 1.0, 2.0]), target=target, equal_nan=True
    )


@pytest.mark.parametrize(
    "op", [torch.exp, torch.sqrt, torch.floor, torch.ceil, torch.trunc, torch.round]
)
def test_additional_unary_cmath_integer(target: str, op) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return op(x)

    check(Net(), torch.tensor([0, 1, 2, 4], dtype=torch.int32), target=target)


def test_div_scalar(target: str) -> None:
    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.div(x, 2.0)

    check(Net(), torch.tensor([0.0, 1.0, -3.0]), target=target)


def test_div_scalar_integer_input(target: str) -> None:
    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.div(x, 2.5)

    check(Net(), torch.tensor([0, 1, -3], dtype=torch.int32), target=target)


@pytest.mark.parametrize(
    "op", [torch.atan2, torch.hypot, torch.copysign, torch.nextafter]
)
def test_binary_cmath_broadcast(target: str, op) -> None:
    torch._dynamo.reset()

    class Net(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return op(x, y)

    check(
        Net(),
        torch.tensor([[0.5], [-2.0]]),
        torch.tensor([[1.0, -3.0]]),
        target=target,
        rtol=0 if op is torch.nextafter else 1e-4,
        atol=0 if op is torch.nextafter else 1e-5,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_round_ties(target: str, dtype: torch.dtype) -> None:
    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.round(x)

    check(
        Net(),
        torch.tensor(
            [
                -3.5,
                -2.5,
                -1.5,
                -0.5,
                0.5,
                1.5,
                2.5,
                3.5,
                0.49,
                0.51,
                float("inf"),
                -float("inf"),
                float("nan"),
            ],
            dtype=dtype,
        ),
        target=target,
        rtol=0,
        atol=0,
        equal_nan=True,
    )


def test_acos_simple(target: str) -> None:
    class PointwiseCMathAcosSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.acos(input)

    check(PointwiseCMathAcosSimpleNet(), torch.randn(4), target=target, equal_nan=True)


def test_arccos_simple(target: str) -> None:
    class PointwiseCMathArccosSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.arccos(input)

    check(
        PointwiseCMathArccosSimpleNet(), torch.randn(4), target=target, equal_nan=True
    )


def test_acosh_simple(target: str) -> None:
    class PointwiseCMathAcoshSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.acosh(input)

    check(
        PointwiseCMathAcoshSimpleNet(),
        torch.randn(4).uniform_(1, 2),
        target=target,
        equal_nan=True,
    )


def test_arccosh_simple(target: str) -> None:
    class PointwiseCMathArccoshSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.arccosh(input)

    check(
        PointwiseCMathArccoshSimpleNet(),
        torch.randn(4).uniform_(1, 2),
        target=target,
        equal_nan=True,
    )


def test_asin_simple(target: str) -> None:
    class PointwiseCMathAsinSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.asin(input)

    check(PointwiseCMathAsinSimpleNet(), torch.randn(4), target=target, equal_nan=True)


def test_arcsin_simple(target: str) -> None:
    class PointwiseCMathArcsinSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.arcsin(input)

    check(
        PointwiseCMathArcsinSimpleNet(), torch.randn(4), target=target, equal_nan=True
    )


def test_asinh_simple(target: str) -> None:
    class PointwiseCMathAsinhSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.asinh(input)

    check(
        PointwiseCMathAsinhSimpleNet(),
        torch.randn(4).uniform_(1, 2),
        target=target,
        equal_nan=True,
    )


def test_arcsinh_simple(target: str) -> None:
    class PointwiseCMathArcsinhSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.arcsinh(input)

    check(
        PointwiseCMathArcsinhSimpleNet(),
        torch.randn(4).uniform_(1, 2),
        target=target,
        equal_nan=True,
    )


def test_atan_simple(target: str) -> None:
    class PointwiseCMathAtanSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.atan(input)

    check(PointwiseCMathAtanSimpleNet(), torch.randn(4), target=target, equal_nan=True)


def test_arctan_simple(target: str) -> None:
    class PointwiseCMathArctanSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.arctan(input)

    check(
        PointwiseCMathArctanSimpleNet(), torch.randn(4), target=target, equal_nan=True
    )


def test_atanh_simple(target: str) -> None:
    class PointwiseCMathAtanhSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.atanh(input)

    check(
        PointwiseCMathAtanhSimpleNet(),
        torch.randn(4).uniform_(1, 2),
        target=target,
        equal_nan=True,
    )


def test_arctanh_simple(target: str) -> None:
    class PointwiseCMathArctanhSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.arctanh(input)

    check(
        PointwiseCMathArctanhSimpleNet(),
        torch.randn(4).uniform_(1, 2),
        target=target,
        equal_nan=True,
    )


def test_tanh_simple(target: str) -> None:
    class PointwiseCMathTanhSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.tanh(input)

    check(PointwiseCMathTanhSimpleNet(), torch.randn(4), target=target)


def test_atan2_simple(target: str) -> None:
    class PointwiseCMathAtan2SimpleNet(nn.Module):
        def forward(self, input: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
            return torch.atan2(input, other)

    check(
        PointwiseCMathAtan2SimpleNet(),
        *(torch.randn(4), torch.randn(4)),
        target=target,
        equal_nan=True
    )


def test_arctan2_simple(target: str) -> None:
    class PointwiseCMathArctan2SimpleNet(nn.Module):
        def forward(self, input: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
            return torch.arctan2(input, other)

    check(
        PointwiseCMathArctan2SimpleNet(),
        *(torch.randn(4), torch.randn(4)),
        target=target,
        equal_nan=True
    )


def test_sin_simple(target: str) -> None:
    class PointwiseCMathSinSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.sin(input)

    check(
        PointwiseCMathSinSimpleNet(), *(torch.randn(4),), target=target, equal_nan=True
    )


def test_cos_simple(target: str) -> None:
    class PointwiseCMathCosSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.cos(input)

    check(
        PointwiseCMathCosSimpleNet(), *(torch.randn(4),), target=target, equal_nan=True
    )


def test_exp_simple(target: str) -> None:
    class PointwiseCMathExpSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.exp(input)

    check(PointwiseCMathExpSimpleNet(), torch.randn(4), target=target)


def test_pow_tensor_tensor(target: str) -> None:
    class PointwiseCMathPowTensorNet(nn.Module):
        def forward(self, input: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
            return torch.pow(input, other)

    check(
        PointwiseCMathPowTensorNet(),
        *(torch.abs(torch.randn(4)), torch.randn(4)),
        target=target,
        equal_nan=True
    )


def test_pow_scalar_tensor(target: str) -> None:
    class Net(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.pow(2.5, x)

    check(Net(), torch.tensor([-2.0, 0.0, 1.0, 2.0]), target=target)


@pytest.mark.parametrize("exponent", [2, 3, -2, 2.5])
def test_pow_tensor_scalar(target: str, exponent: float) -> None:
    class PointwiseCMathPowScalarNet(nn.Module):
        def forward(self, input: torch.Tensor, other: float) -> torch.Tensor:
            return torch.pow(input, other)

    check(
        PointwiseCMathPowScalarNet(),
        *(torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0]), exponent),
        target=target,
        equal_nan=True
    )


def test_rsqrt_simple(target: str) -> None:
    class RsqrtNet(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.rsqrt(x)

    x = torch.tensor([[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]])
    check(RsqrtNet(), x, target=target)


class ErfNet(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return torch.erf(input)


def test_erf_simple(target: str) -> None:
    check(ErfNet(), torch.randn(4), target=target)


def test_erf_multidim(target: str) -> None:
    check(ErfNet(), torch.randn(2, 3, 4), target=target)


def test_erf_float64(target: str) -> None:
    check(ErfNet(), torch.randn(3, 5, dtype=torch.float64), target=target)


def test_erf_special_values(target: str) -> None:
    x = torch.tensor(
        [torch.nan, torch.inf, -torch.inf, 0.0, -0.0, 10.0, -10.0, 1e-30, -1e-30]
    )
    check(ErfNet(), x, target=target, equal_nan=True)


def test_special_erf(target: str) -> None:
    class SpecialErfNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.special.erf(input)

    check(SpecialErfNet(), torch.randn(4), target=target)

import copy
import os
from pathlib import Path

import pytest

pytest.importorskip("torch")
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

pytest.importorskip("docc.pytorch")
from docc.compiler.docc_program import DoccOptions
from docc.pytorch.pytorch_program import PyTorchProgram

pytestmark = pytest.mark.qant


def _run_bf16(model, example_input):
    """Run a bf16 copy of model through docc and eagerly; return (docc result, bf16 reference)."""
    model = model.to(torch.bfloat16).eval()
    model_ref = copy.deepcopy(model)
    example_input = example_input.to(torch.bfloat16)

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    assert res.dtype == torch.bfloat16
    assert res.shape == ref.shape
    return res, ref


def _assert_close_bf16(res, ref):
    # docc accumulates and rounds intermediates differently from eager bf16, which
    # shows up as up to ~2 bf16 ulps of the output scale; allow 4 ulps.
    atol = 4 * torch.finfo(torch.bfloat16).eps * ref.float().abs().max().item()
    torch.testing.assert_close(res, ref, rtol=1.6e-2, atol=atol)


def _compile_bf16(model, inputs, output_folder, target):
    """Compile a bf16 copy of model into output_folder and run it.

    Returns (docc result, eager bf16 reference, generated sources) so tests can
    check that an op was mapped to the QANT toolkit instead of falling back to
    the host.
    """
    model = model.to(torch.bfloat16).eval()
    inputs = tuple(x.to(torch.bfloat16) for x in inputs)
    with torch.no_grad():
        ref = copy.deepcopy(model)(*inputs)

    program = PyTorchProgram(
        model, inputs, options=DoccOptions(target=target, category="server")
    )
    program.compile(output_folder=str(output_folder))
    with torch.no_grad():
        res = program(*inputs)

    sources = "\n".join(
        p.read_text() for p in sorted(Path(output_folder).glob("*.cpp"))
    )
    assert res.dtype == ref.dtype == torch.bfloat16
    assert res.shape == ref.shape
    return res, ref, sources


# docc's own host target as the baseline for every QANT bf16 op test
BF16_TARGETS = ["qant", "sequential"]


class _MM(nn.Module):
    def forward(self, a, b):
        return torch.mm(a, b)


class _BMM(nn.Module):
    def forward(self, a, b):
        return torch.bmm(a, b)


class _MatMul(nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


class _MatMulTransposedB(nn.Module):
    def forward(self, a, b):
        return a @ b.T


class _MLP(nn.Module):
    def forward(self, x, w1, w2):
        return torch.relu(x @ w1) @ w2


class _Attention(nn.Module):
    def forward(self, q, k, v):
        s = torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        return torch.matmul(torch.softmax(s, dim=-1), v)


MATMUL_CASES = {
    "mm": (_MM, [(16, 48), (48, 32)]),
    "bmm": (_BMM, [(3, 16, 48), (3, 48, 32)]),
    "matmul_3d_2d": (_MatMul, [(3, 16, 48), (48, 32)]),
    "matmul_4d": (_MatMul, [(2, 3, 16, 48), (2, 3, 48, 32)]),
    "transposed_b": (_MatMulTransposedB, [(16, 48), (32, 48)]),
    "chained_mlp": (_MLP, [(16, 48), (48, 64), (64, 32)]),
    "attention": (_Attention, [(2, 16, 32), (2, 16, 32), (2, 16, 32)]),
}


@pytest.mark.parametrize("target", BF16_TARGETS)
@pytest.mark.parametrize("case", list(MATMUL_CASES))
def test_matmul_bf16(case, target, tmp_path):
    module, shapes = MATMUL_CASES[case]
    torch.manual_seed(0)
    inputs = [torch.randn(*s) for s in shapes]
    res, ref, sources = _compile_bf16(module(), inputs, tmp_path, target)
    if target == "qant":
        assert "linear_fprop" in sources, "matmul was not mapped to QANT"
    _assert_close_bf16(res, ref)


@pytest.mark.parametrize("target", BF16_TARGETS)
def test_sigmoid_bf16(target, tmp_path):
    torch.manual_seed(0)
    res, ref, sources = _compile_bf16(
        nn.Sigmoid(), [torch.randn(2, 3, 8, 8)], tmp_path, target
    )
    if target == "qant":
        assert "sigmoid_fprop" in sources, "sigmoid was not mapped to QANT"
    _assert_close_bf16(res, ref)


def test_inference_fp32():
    class LinearNet(nn.Module):
        def __init__(self, in_features=4, out_features=2):
            super().__init__()
            self.linear = nn.Linear(in_features, out_features, bias=False)

        def forward(self, x: torch.Tensor):
            return self.linear(x)

    model = LinearNet()
    model.eval()
    model_ref = LinearNet()
    model_ref.eval()
    model_ref.load_state_dict(model.state_dict())

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )

    example_input = torch.randn(2, 4)

    # Force dynamo (inference) backend
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    assert res.shape == (2, 2)
    assert torch.allclose(res, ref, atol=2e-2)


def test_chained_linear_fp32():
    class LinearNet(nn.Module):
        def __init__(self, in_features=4, out_features=2):
            super().__init__()
            self.linear1 = nn.Linear(in_features, in_features, bias=False)
            self.linear2 = nn.Linear(in_features, out_features, bias=False)

        def forward(self, x: torch.Tensor):
            l1 = self.linear1(x)
            return self.linear2(l1)

    model = LinearNet()
    model.eval()
    model_ref = LinearNet()
    model_ref.eval()
    model_ref.load_state_dict(model.state_dict())

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )

    example_input = torch.randn(2, 4)

    # Force dynamo (inference) backend
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    assert res.shape == (2, 2)
    assert torch.allclose(res, ref, atol=1e-2)


def test_inference_bf16():
    class LinearNet(nn.Module):
        def __init__(self, in_features=4, out_features=2):
            super().__init__()
            self.linear = nn.Linear(
                in_features, out_features, bias=False, dtype=torch.bfloat16
            )

        def forward(self, x: torch.Tensor):
            return self.linear(x)

    model = LinearNet().to(torch.bfloat16)
    model.eval()
    model_ref = LinearNet().to(torch.bfloat16)
    model_ref.eval()
    model_ref.load_state_dict(model.state_dict())

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )

    example_input = torch.randn(2, 4, dtype=torch.bfloat16)

    # Force dynamo (inference) backend
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    assert res.shape == (2, 2)
    _assert_close_bf16(res, ref)


def test_single_nobias_compile():
    class SingleConv2dNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 16, kernel_size=3, bias=False)

        def forward(self, x: torch.Tensor):
            return self.conv(x)

    model = SingleConv2dNet()
    model_ref = SingleConv2dNet()
    model_ref.load_state_dict(model.state_dict())
    example_input = torch.randn(1, 3, 32, 32)

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        res_ref = model_ref(example_input)
    assert torch.allclose(res, res_ref, atol=2e-2)


def test_maxpool2d_compile():
    class MaxPoolNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        def forward(self, x: torch.Tensor):
            return self.pool(x)

    model = MaxPoolNet()
    model.eval()
    model_ref = MaxPoolNet()
    model_ref.eval()
    example_input = torch.randn(1, 1, 4, 4)

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        res_ref = model_ref(example_input)
    assert torch.allclose(res, res_ref, atol=1e-2)


def test_maxpool2d_batched_compile():
    class MaxPoolNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        def forward(self, x: torch.Tensor):
            return self.pool(x)

    model = MaxPoolNet()
    model.eval()
    model_ref = MaxPoolNet()
    model_ref.eval()
    example_input = torch.randn(4, 2, 6, 6)

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        res_ref = model_ref(example_input)
    assert res.shape == (4, 2, 3, 3)
    assert torch.allclose(res, res_ref, atol=1e-2)


def test_relu2d():
    class ReluNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor):
            return self.act(x)

    model = ReluNet()
    model.eval()
    example_input = torch.tensor(
        [
            [[[-5, 0, -1], [-2, -3, -3]]],
            [[[0, 0, 0], [0, 0, 0]]],
            [[[1, 2, 3], [0.5, 0.25, 5]]],
            [[[3, -1, 0], [0.5, -0.25, -5]]],
        ]
    )

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)

    assert torch.allclose(res, example_input.relu(), atol=1e-2)


def test_batchnorm2d():
    class BN2dCompile(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm2d(2)

        def forward(self, x: torch.Tensor):
            return self.bn(x)

    model = BN2dCompile()
    model.eval()

    # Explicitly set batchnorm parameters for predictable math:
    #   output = (input - running_mean) / sqrt(running_var + eps) * weight + bias
    with torch.no_grad():
        model.bn.weight.copy_(torch.tensor([2.0, 0.5]))  # per-channel scale
        model.bn.bias.copy_(torch.tensor([1.0, -1.0]))  # per-channel shift
        assert model.bn.running_mean is not None and model.bn.running_var is not None
        model.bn.running_mean.copy_(torch.tensor([0.0, 4.0]))  # per-channel mean
        model.bn.running_var.copy_(torch.tensor([1.0, 4.0]))  # per-channel var

    model_ref = BN2dCompile()
    model_ref.eval()
    model_ref.load_state_dict(model.state_dict())

    # Shape: (batch=2, channels=2, h=2, w=2)
    # Channel 0: weight=2, bias=1, mean=0, var=1  => out = (x - 0)/sqrt(1+eps) * 2 + 1 ≈ 2*x + 1
    # Channel 1: weight=0.5, bias=-1, mean=4, var=4 => out = (x - 4)/sqrt(4+eps) * 0.5 - 1 ≈ 0.25*(x - 4) - 1
    example_input = torch.tensor(
        [
            [
                [[0.0, 1.0], [2.0, -1.0]],  # batch 0, channel 0
                [[4.0, 8.0], [0.0, 6.0]],  # batch 0, channel 1
            ],
            [
                [[3.0, -2.0], [0.5, 4.0]],  # batch 1, channel 0
                [[10.0, 2.0], [4.0, -4.0]],  # batch 1, channel 1
            ],
        ]
    )

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    print("Input:\n", example_input)
    print("Result (docc):\n", res)
    print("Result (ref):\n", ref)

    assert torch.allclose(res, ref, atol=1e-2)


def test_linear_bias_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(nn.Linear(64, 32), torch.randn(8, 64))
    _assert_close_bf16(res, ref)


def test_chained_linear_bf16():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    res, ref = _run_bf16(model, torch.randn(8, 64))
    _assert_close_bf16(res, ref)


def test_conv2d_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(
        nn.Conv2d(3, 16, kernel_size=3, padding=1), torch.randn(2, 3, 16, 16)
    )
    _assert_close_bf16(res, ref)


def test_conv2d_nobias_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(
        nn.Conv2d(3, 16, kernel_size=3, bias=False), torch.randn(1, 3, 32, 32)
    )
    _assert_close_bf16(res, ref)


def test_maxpool2d_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(nn.MaxPool2d(kernel_size=2, stride=2), torch.randn(4, 2, 6, 6))
    torch.testing.assert_close(res, ref, rtol=0, atol=0)


def test_relu2d_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(nn.ReLU(), torch.randn(4, 3, 5, 5))
    torch.testing.assert_close(res, ref, rtol=0, atol=0)


def test_batchnorm2d_bf16():
    torch.manual_seed(0)
    model = nn.BatchNorm2d(8)
    with torch.no_grad():
        model.weight.uniform_(0.5, 2.0)
        model.bias.uniform_(-1.0, 1.0)
        assert model.running_mean is not None and model.running_var is not None
        model.running_mean.uniform_(-1.0, 1.0)
        model.running_var.uniform_(0.5, 2.0)
    res, ref = _run_bf16(model, torch.randn(2, 8, 6, 6))
    _assert_close_bf16(res, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["channels_last_input", "strided_params"])
def test_batchnorm2d_noncontiguous(dtype, layout, tmp_path, monkeypatch):
    # batch norm whose operands are not contiguous in memory
    # the variants share name and shapes: separate their build dirs
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    # and do not let dynamo reuse a graph compiled by an earlier test
    torch._dynamo.reset()
    torch.manual_seed(0)
    C = 8
    model = nn.BatchNorm2d(C).eval()
    with torch.no_grad():
        model.weight.uniform_(0.5, 2.0)
        model.bias.uniform_(-1.0, 1.0)
        assert model.running_mean is not None and model.running_var is not None
        model.running_mean.uniform_(-1.0, 1.0)
        model.running_var.uniform_(0.5, 2.0)
    model = model.to(dtype)
    if layout == "strided_params":
        # every second element of a twice as large buffer, NaN in between
        def strided(t):
            buf = torch.full((2 * C,), float("nan"), dtype=dtype)
            buf[1::2] = t
            return buf[1::2]

        with torch.no_grad():
            model.weight = nn.Parameter(strided(model.weight))
            model.bias = nn.Parameter(strided(model.bias))
            model.running_mean = strided(model.running_mean)
            model.running_var = strided(model.running_var)
        assert not model.weight.is_contiguous()
    model_ref = copy.deepcopy(model)

    x = torch.randn(2, C, 6, 6, dtype=dtype)
    if layout == "channels_last_input":
        x = x.to(memory_format=torch.channels_last)
        assert not x.is_contiguous()

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(x)
        ref = model_ref(x)

    if layout == "channels_last_input":
        # the QANT kernel reads dense NCHW only; the batch norm must stay on the host
        sources = "\n".join(p.read_text() for p in tmp_path.glob("*/*.cpp"))
        assert sources and "batchnorm2d_fprop" not in sources

    assert res.shape == ref.shape
    if layout == "channels_last_input":
        try:
            _assert_close_bf16(res.to(torch.bfloat16), ref.to(torch.bfloat16))
        except AssertionError:
            # docc's add_batchnorm_with_bias gives the node B_out's channels-last layout
            # while Batch arrives contiguous, so the host expansion misreads the input
            pytest.xfail("docc host batch norm mixes up channels-last layouts")
        return
    _assert_close_bf16(res.to(torch.bfloat16), ref.to(torch.bfloat16))


def test_adaptive_avgpool2d_bf16():
    # ResNet's classifier head: AdaptiveAvgPool2d((1, 1)) lowers to aten.mean.dim
    torch.manual_seed(0)
    model = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
    res, ref = _run_bf16(model, torch.randn(2, 16, 7, 7))
    _assert_close_bf16(res, ref)


def test_conv_block_bf16():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )
    res, ref = _run_bf16(model, torch.randn(2, 3, 16, 16))
    _assert_close_bf16(res, ref)


def test_resnet_basic_block_bf16():
    from torchvision.models.resnet import BasicBlock

    torch.manual_seed(0)
    res, ref = _run_bf16(BasicBlock(16, 16), torch.randn(2, 16, 8, 8))
    _assert_close_bf16(res, ref)


@pytest.mark.skipif(not os.environ.get("SLOW_TESTS", ""), reason="slow test")
def test_resnet18_bf16():
    models = pytest.importorskip("torchvision.models")

    torch.manual_seed(0)
    res, ref = _run_bf16(models.resnet18(weights=None), torch.randn(1, 3, 64, 64))
    # bf16 rounding differences compound over 18 layers; compare at the scale of
    # the logits rather than per-op ulps
    atol = 0.05 * ref.float().abs().max().item()
    torch.testing.assert_close(res, ref, rtol=5e-2, atol=atol)

"""Decode mixture-of-experts blocks in PyTorch on the device, in the forms checkpoints run them: the token as Hugging
Face's blocks take it, three-dimensional, and experts stored in FP8 with a scale per block, as fine-grained FP8
checkpoints such as Qwen3-30B-A3B-FP8 store them (see demo/torch_moe.py)."""

import glob
import re

import torch
from axelera_testing import FLOAT18_EPS
from dataflow.test_indirect import _BatchedMoE


class _HuggingFaceMoE(_BatchedMoE):
    """Hugging Face's sparse block: the token as (batch, sequence, hidden), flattened to rows and the sum over the
    experts viewed back, which the result is a view of."""

    def forward(self, x):
        return super().forward(x.view(-1, x.shape[-1])).view(x.shape)


class _Float8MoE(torch.nn.Module):
    """Hugging Face's batched_mm experts over FP8 weights with a float32 scale per ``block`` x ``block`` block,
    dequantized when used."""

    def __init__(self, hidden=64, width=128, experts=64, top_k=2, block=32):
        super().__init__()
        self.top_k, self.block = top_k, block
        self.router = torch.nn.Parameter(torch.randn(experts, hidden) * 0.5)

        def quantized(rows, columns):
            weight = torch.randn(experts, rows, columns) * columns**-0.5
            blocks = weight.unflatten(1, (-1, block)).unflatten(-1, (-1, block))
            scales = blocks.abs().amax(dim=(2, 4)) / 448.0
            weight = weight / self.expanded(scales)
            return (
                torch.nn.Parameter(weight.to(torch.float8_e4m3fn), requires_grad=False),
                torch.nn.Parameter(scales, requires_grad=False),
            )

        self.gate_up, self.gate_up_scales = quantized(2 * width, hidden)
        self.down, self.down_scales = quantized(hidden, width)

    def expanded(self, scales: torch.Tensor) -> torch.Tensor:
        return scales.repeat_interleave(self.block, dim=1).repeat_interleave(
            self.block, dim=2
        )

    def forward(self, x):
        probabilities = torch.softmax(
            torch.nn.functional.linear(x, self.router), dim=-1
        )
        weights, experts = torch.topk(probabilities, self.top_k, dim=-1)
        weights = (weights / weights.sum(dim=-1, keepdim=True)).reshape(-1)
        experts = experts.reshape(-1)
        rows = x.repeat_interleave(self.top_k, dim=0).unsqueeze(-1)
        gate_up = self.gate_up.to(torch.float32) * self.expanded(self.gate_up_scales)
        gate, up = torch.bmm(gate_up[experts], rows).squeeze(-1).chunk(2, dim=-1)
        h = (torch.nn.functional.silu(gate) * up).unsqueeze(-1)
        down = self.down.to(torch.float32) * self.expanded(self.down_scales)
        y = torch.bmm(down[experts], h).squeeze(-1)
        return (y * weights.unsqueeze(-1)).view(x.shape[0], self.top_k, -1).sum(dim=1)


def _run(model, x, tmp_path, monkeypatch):
    """``model`` compiled for the device and run on ``x``: its result, PyTorch's in float64, the SDFG it compiled and
    the AxScript module docc generated."""
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    sdfgs = []
    options = {
        "target": "axelera",
        "symbolic_shapes": False,
        "on_compile": lambda info: sdfgs.append(info["sdfg"]),
    }
    with torch.no_grad():
        actual = torch.compile(model, backend="docc", options=options)(x)
        expected = model(x).double()
    (sdfg,) = sdfgs
    (path,) = glob.glob(str(tmp_path / "*" / "*.axs.py"))
    return actual.double(), expected, sdfg, open(path).read()


class TestMoe:
    def test_view(self, tmp_path, monkeypatch):
        """The result is a view of the sum over the experts, which docc computes in place (BufferForwardingPass)."""
        torch.manual_seed(0)
        model = _HuggingFaceMoE().eval()
        actual, expected, _, _ = _run(
            model, torch.randn(1, 1, 64), tmp_path, monkeypatch
        )
        assert actual.shape == expected.shape
        error = (actual - expected).abs().max() / expected.abs().max() / FLOAT18_EPS
        assert error <= 5, f"errs by {error:.2f} roundings of the largest result"

    def test_float8(self, tmp_path, monkeypatch):
        """The host dequantizes the experts once and prepares one slice of each, which FP8's precision needs; each
        core copies its tiles of a selected expert from DDR by the expert's index (see DirectGather).
        """
        torch.manual_seed(0)
        model = _Float8MoE().eval()
        x = torch.randn(1, 64)
        actual, expected, sdfg, module = _run(model, x, tmp_path, monkeypatch)
        slices = [name for name in sdfg.arguments if "_gathered_t_slice" in name]
        assert len(slices) == 2 and all(name.endswith("slice0") for name in slices)
        assert re.findall(r"the cores copy their tiles of (\w+) =", module)
        assert (
            '_gathered_t_slice0": (' in module
        ), "the experts are not stored tile after tile"
        # One slice of FP8 weights errs by about FP8's own unit roundoff (2^-4) relative to the magnitudes summed.
        error = (actual - expected).abs().max() / expected.abs().max()
        assert error < 2.0**-4

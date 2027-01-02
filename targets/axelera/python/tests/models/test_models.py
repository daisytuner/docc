"""Small NumPy and PyTorch models compiled for Axelera: each must compute the reference within the
precision of the MVM's matmuls: each matmul's budget (MATMUL_ROUNDINGS) of float18 roundings of the largest result.
"""

from pathlib import Path

import numpy as np
import torch
from axelera_testing import FLOAT18_EPS, MATMUL_ROUNDINGS, axelera, not_production_grade
from traffic_testing import Traffic

from models.torch_testing import assert_close


class _Decoder(torch.nn.Module):
    """A Llama-style block: RMSNorm, single-head attention, residual, RMSNorm, SwiGLU, residual."""

    def __init__(self, dim=128, hidden=256):
        super().__init__()
        self.dim = dim
        self.norm1 = torch.nn.RMSNorm(dim, eps=1e-6)
        self.wq, self.wk, self.wv, self.wo = (
            torch.nn.Linear(dim, dim, bias=False) for _ in range(4)
        )
        self.norm2 = torch.nn.RMSNorm(dim, eps=1e-6)
        self.w1 = torch.nn.Linear(dim, hidden, bias=False)
        self.w3 = torch.nn.Linear(dim, hidden, bias=False)
        self.w2 = torch.nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        h = self.norm1(x)
        q, k, v = self.wq(h), self.wk(h), self.wv(h)
        p = torch.softmax((q @ k.T) * (self.dim**-0.5), dim=-1)
        x = x + self.wo(p @ v)
        h = self.norm2(x)
        return x + self.w2(torch.nn.functional.silu(self.w1(h)) * self.w3(h))


def test_mlp(traffic):
    # nn.Linear stores its weights (out, in); the MVM gets them transposed.
    model = torch.nn.Sequential(
        torch.nn.Linear(128, 128, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 128, bias=False),
    ).eval()
    assert_close(model, (torch.randn(128, 128),), 2 * MATMUL_ROUNDINGS)
    traffic.check(
        Traffic(
            bound_ddr=197632, bound_l1=197632, planned=397312, ddr=397312, l1=397312
        ),
    )


def test_numpy_mlp_with_short_first_layer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "python"))
    from benchmarks.npbench.deep_learning.mlp.test_mlp import kernel

    rng = np.random.default_rng(42)
    inputs = [rng.uniform(-0.25, 0.25, (8, 3)).astype(np.float32)]
    for k in (3, 64, 64):
        inputs.extend(
            [
                rng.uniform(-0.125, 0.125, (k, 64)).astype(np.float32),
                rng.uniform(-0.25, 0.25, 64).astype(np.float32),
            ]
        )
    original = [value.copy() for value in inputs]
    value = inputs[0].astype(np.float64)
    error = 0.0
    u = FLOAT18_EPS
    for layer in range(3):
        weights, bias = (
            x.astype(np.float64) for x in inputs[1 + 2 * layer : 3 + 2 * layer]
        )
        propagated = error * np.max(np.sum(np.abs(weights), axis=0))
        local = (
            MATMUL_ROUNDINGS
            * u
            * (np.max(np.abs(value) @ np.abs(weights)) + propagated)
        )
        value = value @ weights
        error = propagated + local + u * np.max(np.abs(bias))
        error += u * (np.max(np.abs(value)) + np.max(np.abs(bias)) + error)
        value += bias
        if layer < 2:
            value = np.maximum(value, 0)
    expected = kernel(*(x.astype(np.float64) for x in inputs))
    # Softmax's input perturbation changes probabilities by at most exp(2*error)-1 relatively.
    tolerance = np.expm1(2 * error) + 5 * u * np.exp(2 * error)
    actual = axelera(kernel)(*inputs)
    assert actual.shape == (8, 64)
    assert np.ptp(expected) > 0.001
    assert np.max(np.abs(actual - expected)) <= tolerance * np.max(expected)
    for actual_input, original_input in zip(inputs, original):
        np.testing.assert_array_equal(actual_input, original_input)


@not_production_grade("compiles and runs for minutes; no budget measured on a card yet")
def test_decoder_block(traffic):
    assert_close(_Decoder().eval(), (torch.randn(128, 128),), None, cores=2)
    traffic.check(
        Traffic(
            bound_ddr=787456, bound_l1=787456, planned=1552896, ddr=829952, l1=3947008
        ),
    )

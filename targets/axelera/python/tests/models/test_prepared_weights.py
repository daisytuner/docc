"""The weights of torch programs compiled for Axelera, sliced once on the host (see docc.axelera.prepared_weights)."""

import ast
import glob
import json
import re

import numpy as np
import pytest
import torch
from axelera_testing import FLOAT18_EPS
from docc.axelera import device, dma_bytes, host_bytes
from docc.axelera.prepared_weights import ozaki_matmul, prepare

from models.torch_testing import compiled

# Two slices keep about 15 bits of each row and column, beyond the 11 of float18, in which the DPU reconstructs the
# result and adds the bias: each of these sums rounds by up to one float18 unit roundoff.
TOLERANCE = 4 * FLOAT18_EPS


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).abs().max() / expected.abs().max()).item()


def test_prepared_slices_reconstruct_the_matrix():
    b = torch.randn(40, 16) * torch.logspace(2, -2, 16)
    scales, slices = prepare(b, 2)
    assert [s.dtype for s in slices] == [torch.int8, torch.int8]
    assert all(s.is_contiguous() for s in slices)
    x = torch.randn(8, 40)
    assert _relative_error(ozaki_matmul(x, scales, slices), x @ b) < 1e-4


def test_changed_weights_are_sliced_again():
    model = torch.nn.Linear(128, 64).eval()
    program = compiled(model)
    x = torch.randn(64, 128)
    with torch.no_grad():
        assert _relative_error(program(x), model(x)) < TOLERANCE
        model.weight.mul_(-2.0)
        assert _relative_error(program(x), model(x)) < TOLERANCE


@pytest.mark.parametrize(
    "shape", [(64, 128), (1, 64, 128)], ids=["matrix", "batch_of_one"]
)
def test_program_slices_only_the_activations(shape):
    """Activations with leading dimensions, as Hugging Face's models pass a batch of one, multiply as one matrix."""
    sdfgs = []
    model = torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False)).eval()
    options = {
        "target": "axelera",
        "symbolic_shapes": False,
        "on_compile": lambda info: sdfgs.append(info["sdfg"]),
    }
    x = torch.randn(*shape)
    with torch.no_grad():
        actual = torch.compile(model, backend="docc", options=options)(x)
        assert actual.shape == shape
        assert _relative_error(actual, model(x)) < TOLERANCE
    (sdfg,) = sdfgs
    arguments = list(sdfg.arguments)
    assert any(name.endswith("_ozaki_slice1") for name in arguments)
    assert not any(name.endswith("_weight_") for name in arguments)
    json = sdfg.to_json()
    assert "_oz_a_slice" in json
    assert "_oz_b_slice" not in json


def test_explicit_slices_slice_the_activations_alike():
    """``ozaki1:s`` sets the slices of both operands: with one, as Axelera's int8 matmuls, the activations take one
    slice like the weights, rather than the two their float32 needs."""
    sdfgs = []
    model = torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False)).eval()
    options = {
        "target": "axelera",
        "symbolic_shapes": False,
        "contraction_precision": "ozaki1:1",
        "on_compile": lambda info: sdfgs.append(info["sdfg"]),
    }
    with torch.no_grad():
        torch.compile(model, backend="docc", options=options)(torch.randn(64, 128))
    (sdfg,) = sdfgs
    json = sdfg.to_json()
    assert "_oz_a_slice0" in json
    assert "_oz_a_slice1" not in json


class _BatchedWeights(torch.nn.Module):
    def __init__(self, batches):
        super().__init__()
        self.w = torch.nn.Parameter(
            torch.randn(batches, 128, 64) * 0.1, requires_grad=False
        )

    def forward(self, x):
        return torch.bmm(x, self.w)


def test_batches_beyond_the_cores_multiply_their_own_rows():
    """With more batches than cores, each core multiplies the rows of each of its batches, which step fusion keeps
    in one tile in L1: every batch, not only each core's first."""
    model = _BatchedWeights(8).eval()
    x = torch.randn(8, 32, 128)
    with torch.no_grad():
        actual = compiled(model, cores=4)(x)
        expected = model(x)
    errors = [_relative_error(actual[b], expected[b]) for b in range(8)]
    assert max(errors) < TOLERANCE, errors


def _linear_module(tmp_path, monkeypatch) -> str:
    """The AxScript module of a 128 -> 64 linear layer without bias, compiled with its weight prepared."""
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    monkeypatch.setenv("DOCC_DEBUG", "dump")
    model = torch.nn.Linear(128, 64, bias=False).eval()
    with torch.no_grad():
        compiled(model)(torch.randn(64, 128))
    (module,) = glob.glob(str(tmp_path / "*" / "*.axs.py"))
    return module


def test_weights_are_uploaded_once(tmp_path, monkeypatch):
    # The weight's two 128 x 64 int8 slices and its 64 float scales once; the activations and results every call.
    module = _linear_module(tmp_path, monkeypatch)
    assert host_bytes(module) == {
        "once": 2 * 128 * 64 + 64 * 4,
        "per_call_in": 64 * 128 * 4,
        "per_call_out": 64 * 64 * 4,
    }


def _module_global(source: str, name: str):
    (line,) = (line for line in source.splitlines() if line.startswith(f"{name} = "))
    return ast.literal_eval(line.split("=", 1)[1].strip())


def _kernel_name(module: str) -> str:
    with open(module) as file:
        (name,) = re.findall(r"@A\.ir_module\nclass (\w+):", file.read())
    return name


def test_a_token_reads_each_weight_slice_once_in_whole_tiles(tmp_path, monkeypatch):
    """A token's product with a weight of several MVM tiles down and along its rows: the module stores each slice tile
    after tile, so that a DMA reads a tile as one block rather than a row at a time, and the host reorders it. Two of
    Ozaki's three products multiply with the first slice, whose tiles each core loads once for both.
    """
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    monkeypatch.setenv("DOCC_DEBUG", "dump")
    model = torch.nn.Linear(2048, 2048, bias=False).eval()
    x = torch.randn(1, 2048)
    with torch.no_grad():
        assert _relative_error(compiled(model)(x), model(x)) < TOLERANCE
    (module,) = glob.glob(str(tmp_path / "*" / "*.axs.py"))
    with open(module) as file:
        layouts = _module_global(file.read(), "_docc_tile_layouts")
    assert sorted(name.rsplit("_ozaki_", 1)[-1] for name in layouts) == [
        "slice0",
        "slice1",
    ]
    for rows, pwords, tile_rows, tile_pwords in layouts.values():
        assert (rows, pwords) == (2048, 32) and tile_pwords < pwords
    # Each slice once, besides the token and the weight's column scales, 2048 floats each, which the cores stage too.
    assert dma_bytes(module)["ddr_to_l1"] == 2 * 2048 * 2048 + 2 * 2048 * 4


def test_device_model_loads_the_weights_once(tmp_path, monkeypatch):
    # The weight's scales and slices are constant tensors the runtime uploads at load; each run takes only x.
    module = _linear_module(tmp_path, monkeypatch)
    model_dir = device.build(module, _kernel_name(module))
    spec = json.loads((model_dir / "model.json").read_text())
    blobs = {pool["name"] for pool in spec["memory_pools"] if "blob_file" in pool}
    assert {"scales", "slice0", "slice1"} <= {
        name.rsplit("_ozaki_", 1)[-1] for name in blobs
    }
    graph = spec["graphs"][device.GRAPH]
    assert [tensor["name"] for tensor in graph["inputs"]] == ["__daisy_l_args_0_"]
    assert len(graph["outputs"]) == 1


class _RowOfTable(torch.nn.Module):
    """A row of a table selected by an index input, then scaled by a weight, both parameters read as they are."""

    def __init__(self) -> None:
        super().__init__()
        self.table = torch.nn.Parameter(torch.randn(256, 128), requires_grad=False)
        self.weight = torch.nn.Parameter(torch.randn(1, 128), requires_grad=False)

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return self.table[index] * self.weight


def test_parameters_read_as_they_are_stay_on_the_device(tmp_path, monkeypatch):
    # The table and the weight are constant arguments, which the device keeps across calls; the index is not.
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    options = {"target": "axelera", "symbolic_shapes": False}
    model = _RowOfTable().eval()
    program = torch.compile(model, backend="docc", options=options)
    with torch.no_grad():
        for index in (3, 255):
            index = torch.tensor([index])
            assert _relative_error(program(index), model(index)) < TOLERANCE
    (module,) = glob.glob(f"{tmp_path}/*/*.axs.py")
    with open(module) as file:
        source = file.read()
    inputs = {
        count: argument
        for argument, direction, count, _ in _module_global(source, "_docc_arguments")
        if direction == "in"
    }
    constant = set(_module_global(source, "_docc_constant_arguments"))
    assert constant == {inputs[256 * 128], inputs[128]}
    assert inputs[1] not in constant


def test_device_uploads_constants_once(tmp_path, monkeypatch):
    # Weights through the model's blobs, x through the worker, and a changed weight written to its blobs again, after
    # which the model is loaded again.
    module = _linear_module(tmp_path, monkeypatch)
    with open(module) as file:
        source = file.read()
    arguments = _module_global(source, "_docc_arguments")
    assert len(_module_global(source, "_docc_constant_arguments")) == 3
    weight = torch.randn(64, 128)
    scales, slices = prepare(weight.t(), 2)
    x = torch.randn(64, 128)
    values = {
        "_ozaki_scales": scales,
        "_ozaki_slice0": slices[0],
        "_ozaki_slice1": slices[1],
    }

    def value(argument, direction, count):
        for suffix, prepared in values.items():
            if argument.endswith(suffix):
                return prepared.numpy().reshape(-1)
        return (
            x.numpy().reshape(-1) if direction == "in" else np.zeros(count, np.float32)
        )

    args = [
        value(argument, direction, count) for argument, direction, count, _ in arguments
    ]
    run = device.load(module, _kernel_name(module))
    run(*args)
    run(*args)
    assert run.constant_uploads == 3
    (out,) = [
        arg for arg, (_, direction, *_) in zip(args, arguments) if direction == "out"
    ]
    expected = x @ weight.t()
    assert _relative_error(torch.from_numpy(out.reshape(64, 64)), expected) < TOLERANCE

    weight = -2.0 * weight
    scales, slices = prepare(weight.t(), 2)
    values.update(
        {
            "_ozaki_scales": scales,
            "_ozaki_slice0": slices[0],
            "_ozaki_slice1": slices[1],
        }
    )
    args = [
        value(argument, direction, count) for argument, direction, count, _ in arguments
    ]
    run(*args)
    assert run.constant_uploads == 6
    (out,) = [
        arg for arg, (_, direction, *_) in zip(args, arguments) if direction == "out"
    ]
    expected = x @ weight.t()
    assert _relative_error(torch.from_numpy(out.reshape(64, 64)), expected) < TOLERANCE


def test_a_scan_over_layers_gathers_each_layers_weights(tmp_path, monkeypatch):
    """A stack of layers as one scan, whose body selects its layer's stacked weights by the layer's index: the body
    compiles once and runs as a loop on the card, the weights are prepared and uploaded once, and the cores read each
    layer's tiles straight from the stack."""
    from torch._higher_order_ops.scan import scan

    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    layers = 3

    class Layers(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Parameter(
                torch.randn(layers, 128, 256) * 0.05, requires_grad=False
            )
            self.down = torch.nn.Parameter(
                torch.randn(layers, 256, 128) * 0.05, requires_grad=False
            )
            self.register_buffer("steps", torch.arange(layers).reshape(layers, 1))

        def forward(self, x):
            up, down = self.up, self.down

            def step(h, layer):
                u = torch.relu(torch.einsum("sk,skn->sn", h, up[layer]))
                return h + torch.einsum("sk,skn->sn", u, down[layer]), layer + 0

            return scan(step, x, self.steps)[0]

    model = Layers().eval()
    x = torch.randn(1, 128)
    options = {"target": "axelera", "symbolic_shapes": False}
    with torch.no_grad():
        actual = torch.compile(
            model, backend="docc", fullgraph=True, dynamic=False, options=options
        )(x)
        assert _relative_error(actual, model(x)) < layers * TOLERANCE
    (module,) = glob.glob(str(tmp_path / "*" / "*.axs.py"))
    uploaded = host_bytes(module)
    assert uploaded["once"] >= 2 * 2 * layers * 128 * 256
    assert uploaded["per_call_in"] < 128 * 256
    with open(module) as file:
        assert "from it, on their RISC-V" in file.read()


def test_runs_on_a_device():
    model = torch.nn.Linear(128, 64).eval()
    x = torch.randn(64, 128)
    with torch.no_grad():
        assert _relative_error(compiled(model)(x), model(x)) < TOLERANCE


class _Float8Linear(torch.nn.Module):
    """A linear layer of FP8 weights with a scale per 64 x 64 block, dequantized as fine-grained FP8 checkpoints do
    (see docc.axelera.fp8_checkpoints)."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        blocks = weight.unflatten(0, (-1, 64)).unflatten(-1, (-1, 64))
        scales = blocks.abs().amax(dim=(1, 3)) / 448.0
        expanded = scales.repeat_interleave(64, dim=0).repeat_interleave(64, dim=1)
        self.weight = torch.nn.Parameter(
            (weight / expanded).to(torch.float8_e4m3fn), requires_grad=False
        )
        self.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)

    def dequantized(self) -> torch.Tensor:
        scales = self.weight_scale_inv.repeat_interleave(64, dim=0)
        return self.weight.to(torch.float32) * scales.repeat_interleave(64, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.dequantized())


def _slice_arguments(model: torch.nn.Module, x: torch.Tensor) -> list[str]:
    """The prepared weight slices ``model`` compiled for Axelera takes, after running it on ``x``."""
    sdfgs = []
    options = {
        "target": "axelera",
        "symbolic_shapes": False,
        "on_compile": lambda info: sdfgs.append(info["sdfg"]),
    }
    with torch.no_grad():
        torch.compile(model, backend="docc", options=options)(x)
    (sdfg,) = sdfgs
    return [name for name in sdfg.arguments if "_ozaki_slice" in name]


class TestSlices:
    """Weights take the slices their own precision needs, at most the two of float18's."""

    def test_float8(self):
        """The host computes the dequantized weight once, from FP8 parameters, whose precision one Ozaki slice
        covers; the activations, float32, take the two slices of float18's precision, two int8 matmuls in all.
        """
        torch.manual_seed(0)
        sdfgs = []
        model = _Float8Linear(torch.randn(128, 128)).eval()
        options = {
            "target": "axelera",
            "symbolic_shapes": False,
            "on_compile": lambda info: sdfgs.append(info["sdfg"]),
        }
        x = torch.randn(64, 128)
        with torch.no_grad():
            actual = torch.compile(model, backend="docc", options=options)(x)
            exact = x.double() @ model.dequantized().double().t()
        (sdfg,) = sdfgs
        arguments = list(sdfg.arguments)
        assert sum("_ozaki_slice" in name for name in arguments) == 1
        # The device takes the weight's scales and slice, not the dequantized weight.
        assert not any(
            name.startswith("_docc_host") and "_ozaki_" not in name
            for name in arguments
        )
        # One slice of the weight: about 1e-2 of the magnitudes, which FP8's own unit roundoff (2^-4) bounds.
        magnitude = x.abs().double() @ model.dequantized().abs().double().t()
        assert ((actual.double() - exact).abs() / magnitude).max() < 2.0**-4

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_wide(self, dtype):
        torch.manual_seed(0)
        model = torch.nn.Linear(128, 64, bias=False).eval().to(dtype)
        assert len(_slice_arguments(model, torch.randn(64, 128).to(dtype))) == 2

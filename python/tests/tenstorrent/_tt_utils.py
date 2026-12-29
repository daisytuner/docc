"""Shared helpers of the Tenstorrent target's TT-NN dispatcher tests.

Each test builds an SDFG with one library node, expands it for the tenstorrent target and checks that the node is
mapped to TT-NN. Tests marked `requires_tt` then compile the SDFG, run it on a Tenstorrent device (or the ttsim
simulator) and compare with NumPy.
"""

import json
import os
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from docc.compiler.compiled_sdfg import CompiledSDFG
from docc.sdfg import Pointer, PrimitiveType, Scalar, TargetOptions, Tensor

TARGET = "tenstorrent"
TTNN = "TTNN"

# Runs on a Wormhole or Blackhole through TT-NN, or on ttsim if TT_METAL_SIMULATOR is set
requires_tt = pytest.mark.skipif(
    not os.path.exists("/dev/tenstorrent") and not os.environ.get("TT_METAL_SIMULATOR"),
    reason="No TT Accelerator or ttsim simulator present",
)

PRIMITIVE_TYPES = {
    np.float32: PrimitiveType.Float,
    ml_dtypes.bfloat16: PrimitiveType.BFloat,
    np.float64: PrimitiveType.Double,
}

# TT-NN computes on bfloat16-based tiles with approximated transcendentals; the tolerances are deliberately loose
TOLERANCES = {
    np.float32: dict(rtol=2e-2, atol=2e-2),
    ml_dtypes.bfloat16: dict(rtol=5e-2, atol=1e-1),
}


def scalar(dtype):
    return Scalar(PRIMITIVE_TYPES[dtype])


def tensor(dtype, shape, strides=None):
    dims = [str(d) for d in shape]
    if strides is None:
        return Tensor(scalar(dtype), dims)
    return Tensor(scalar(dtype), dims, [str(s) for s in strides], "0")


def add_arguments(builder, dtype, *names):
    for name in names:
        builder.add_container(name, Pointer(scalar(dtype)), is_argument=True)


def library_nodes(sdfg):
    """The library nodes of the SDFG, as JSON dicts with "code" and "implementation_type"."""
    found = []

    def walk(value):
        if isinstance(value, dict):
            if value.get("type") == "library_node":
                found.append(value)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(json.loads(sdfg.to_json()))
    return found


def ttnn_nodes(sdfg):
    return [
        node for node in library_nodes(sdfg) if node.get("implementation_type") == TTNN
    ]


def expand(sdfg):
    """Expands the SDFG for the tenstorrent target and returns how many of its library nodes are mapped to TT-NN."""
    sdfg.validate()
    sdfg.expand(TargetOptions(TARGET, "server"))
    sdfg.validate()
    return len(ttnn_nodes(sdfg))


def compile_for_tt(sdfg, output_dir: Path):
    """Schedules and compiles an expanded SDFG for the tenstorrent target; the TT-NN nodes must survive."""
    mapped = len(ttnn_nodes(sdfg))
    options = TargetOptions(TARGET, "server")
    sdfg.simplify()
    sdfg.schedule(options)
    sdfg.validate()
    assert (
        len(ttnn_nodes(sdfg)) == mapped
    ), "TT-NN nodes were lost between expand and codegen"

    output_dir.mkdir(parents=True, exist_ok=True)
    return CompiledSDFG(sdfg._compile(str(output_dir), TARGET), sdfg)


def assert_close(actual, expected, dtype):
    tolerance = TOLERANCES[dtype]
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        rtol=tolerance["rtol"],
        atol=tolerance["atol"],
    )

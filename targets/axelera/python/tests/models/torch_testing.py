"""PyTorch modules compiled for Axelera through torch.compile and docc's backend."""

import numpy as np
import torch
from axelera_testing import FLOAT18_EPS


def compiled(model, cores=None):
    """``model`` compiled for Axelera, its datapaths and matmuls split over ``cores`` AI cores (by default all)."""
    options = {
        "target": "axelera",
        "symbolic_shapes": False,
    }
    if cores:
        options["axelera.num_cores"] = cores
    return torch.compile(model, backend="docc", options=options)


def assert_close(model, inputs, roundings, cores=None):
    """Checks that ``model`` compiled for Axelera computes what PyTorch does on ``inputs`` within ``roundings`` float18
    unit roundoffs (2^-11) of the largest result."""
    with torch.no_grad():
        actual = compiled(model, cores)(*inputs).numpy().astype(np.float64)
        expected = model(*inputs).numpy().astype(np.float64)
    error = np.abs(actual - expected).max() / np.abs(expected).max() / FLOAT18_EPS
    assert (
        error <= roundings
    ), f"errs by {error:.2f} roundings of the largest result, allowed {roundings}"

import os
from pathlib import Path

import numpy as np
import pytest
from axelera_testing import (
    FLOAT18_EPS,
    MATMUL_ROUNDINGS,
    axelera,
    float18_uniform,
    round_float18,
    uniform,
)
from docc.axelera import (
    arch,
    cores,
    device,
    dma_bytes,
    l2_bytes,
    module_arch,
    to_axscript,
)
from docc.sdfg import StructuredSDFG


@pytest.mark.parametrize("logical,physical", [((8, 3), (8, 64)), ((3, 64), (64, 64))])
def test_input_packing_zero_pads_rows_and_columns_without_mutating_the_source(
    logical, physical
):
    source = np.arange(np.prod(logical), dtype=np.float32).reshape(logical)
    original = source.copy()
    result = device.to_pwords(
        source,
        int(np.prod(physical)),
        (physical[0], physical[1] // 64),
        packing=(logical, physical),
    ).reshape(physical)
    expected = np.zeros(physical, dtype=np.float32)
    expected[: logical[0], : logical[1]] = source
    np.testing.assert_array_equal(result, expected)
    flattened = device.to_pwords(
        source.reshape(-1),
        int(np.prod(physical)),
        (physical[0], physical[1] // 64),
        packing=(logical, physical),
    ).reshape(physical)
    np.testing.assert_array_equal(flattened, expected)
    np.testing.assert_array_equal(source, original)
    with pytest.raises(ValueError, match="does not match packing"):
        device.to_pwords(
            source.T,
            int(np.prod(physical)),
            (physical[0], physical[1] // 64),
            packing=(logical, physical),
        )


def test_tile_layout_stores_each_tile_contiguously():
    # A 4 x 3 grid of tiles of 2 rows x 1 PWORD, from a 8 x 3-PWORD matrix: tile (a, b) is block 3 * a + b.
    matrix = np.arange(8 * 3 * 64, dtype=np.float32).reshape(8, 3 * 64)
    result = device.to_pwords(matrix, matrix.size, (24, 1), tiles=(8, 3, 2, 1))
    for a in range(4):
        for b in range(3):
            block = result[2 * (3 * a + b) : 2 * (3 * a + b) + 2].reshape(2, 64)
            np.testing.assert_array_equal(
                block, matrix[2 * a : 2 * a + 2, 64 * b : 64 * b + 64]
            )


def _add(a, b):
    return a + b


def _model_json(compiled) -> str:
    return os.path.join(
        os.path.dirname(compiled.lib_path), "device", "model", "model.json"
    )


def test_axscript_builds_and_runs_on_metis():
    a, b = float18_uniform(512), float18_uniform(512, seed=1)
    compiled = axelera(_add).compile(a, b)
    assert compiled.lib_path.endswith(".axs.py")
    assert module_arch(compiled.lib_path) == "metis"
    assert os.path.exists(_model_json(compiled))
    np.testing.assert_array_equal(compiled(a, b), round_float18(a + b))


@pytest.mark.parametrize("cores", [2, 4])
def test_split_over_cores(cores):
    a, b = float18_uniform(512), float18_uniform(512, seed=1)
    np.testing.assert_array_equal(
        axelera(_add, cores=cores)(a, b), round_float18(a + b)
    )


def test_compiles_for_the_generation_it_is_given():
    # Metis has four AI cores; the module declares the generation alto compiles it for. 64 PWORDs split over all
    # four once a core may take as few as 16.
    a, b = float18_uniform(4096), float18_uniform(4096, seed=1)
    compiled = axelera(_add, cores=4, arch="metis", min_core_pwords=16).compile(a, b)
    assert module_arch(compiled.lib_path) == "metis"
    with open(compiled.lib_path) as module:
        source = module.read()
    assert '_docc_generation = "omega"\n' in source
    assert "_docc_num_cores = 4\n" in source
    np.testing.assert_array_equal(compiled(a, b), round_float18(a + b))

    with pytest.raises(Exception, match="metis has 4 AI cores, not 8"):
        axelera(_add, cores=8, arch="metis").compile(a, b)


def test_generation_comes_from_the_environment_else_metis(monkeypatch):
    monkeypatch.delenv("DOCC_AXELERA_ARCH", raising=False)
    assert arch() == "metis"
    assert cores() == 4
    monkeypatch.setenv("DOCC_AXELERA_ARCH", "Metis")
    assert arch() == "metis"
    assert l2_bytes() == l2_bytes("metis") == (32 << 20) - 1245184
    monkeypatch.setenv("DOCC_AXELERA_ARCH", "titania")
    with pytest.raises(ValueError, match="Unknown Axelera architecture"):
        arch()
    with pytest.raises(ValueError, match="Unknown Axelera architecture"):
        cores("titania")


def _store_partial_pword_inside(a, out):
    out[:2] = a[:2] + 1.0


def test_axscript_rejects_partial_pwords_inside_an_array():
    # The ODR stores the last PWORD whole, which would overwrite out[2:64].
    with pytest.raises(
        RuntimeError, match="stores a partial PWORD to out other than at the end"
    ):
        axelera(_store_partial_pword_inside).compile(uniform(128), uniform(128, seed=1))


def _overwrite_then_contract(x, b):
    x[:] = x * 2.0
    x[:] = x @ b


@pytest.mark.parametrize("cores", [1, 2])
def test_readwrite_argument_with_later_reads_sees_updated_values(cores):
    program = axelera(_overwrite_then_contract, cores=cores)
    b = uniform(64, 64, seed=1)
    for seed in (0, 2):
        x = float18_uniform(64, 64, seed=seed)
        expected = round_float18(x * 2.0).astype(np.float64) @ b.astype(np.float64)
        program(x, b)
        error = np.abs(x - expected).max() / np.abs(expected).max()
        assert error <= MATMUL_ROUNDINGS * FLOAT18_EPS


def _update_head_then_read_tail(x, y):
    x[:64] = x[:64] * 2.0
    y[:] = x[:64] + x[64:]


def test_later_reads_preserve_unwritten_elements():
    x, y = uniform(128), np.empty(64, dtype=np.float32)
    expected = x.copy()
    expected[:64] = round_float18(x[:64] * 2.0)
    program = axelera(_update_head_then_read_tail)
    compiled = program.compile(x, y)
    compiled(x, y)
    np.testing.assert_array_equal(x, expected)
    np.testing.assert_array_equal(
        y, round_float18(expected[:64] + round_float18(expected[64:]))
    )
    assert (
        to_axscript(StructuredSDFG.parse(program.last_sdfg.to_json()))
        == Path(compiled.lib_path).read_text()
    )


def _copy_tail(x):
    x[:64] = x[64:] * 2.0


def test_readwrite_argument_keeps_independent_input_and_output_extents():
    x = float18_uniform(128)
    expected = x.copy()
    expected[:64] = round_float18(x[64:] * 2.0)
    axelera(_copy_tail)(x)
    np.testing.assert_array_equal(x, expected)


def test_uneven_core_split_takes_fewer_cores():
    # 8 PWORDs do not split over 3 cores, but over 2.
    a, b = float18_uniform(512), float18_uniform(512, seed=1)
    compiled = axelera(_add, cores=3, min_core_pwords=1).compile(a, b)
    with open(compiled.lib_path) as module:
        assert "_docc_num_cores = 2\n" in module.read()
    np.testing.assert_array_equal(compiled(a, b), round_float18(a + b))


def test_module_reports_dma_bytes():
    # The 2 KiB matrices a and b are staged in L1 and the sum goes back to DDR.
    a, b = float18_uniform(4, 128), float18_uniform(4, 128, seed=1)
    compiled = axelera(_add).compile(a, b)
    assert dma_bytes(compiled.lib_path) == {
        "ddr_to_l1": 4096,
        "l1_to_ddr": 2048,
        "ddr_to_imc": 0,
        "streamed_in": 0,
        "streamed_out": 0,
    }
    np.testing.assert_array_equal(compiled(a, b), round_float18(a + b))

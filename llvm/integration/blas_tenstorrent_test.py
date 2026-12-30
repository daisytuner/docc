import subprocess
import pytest
import numpy as np

from functools import partial
from pathlib import Path

from test_runner import TestRunner, SDFGVerification


def verify(
    reference_file: Path,
    test_file: Path,
    dtype,
    rtol: float = 1e-05,
    atol: float = 1e-08,
):
    def run(executable):
        process = subprocess.run([executable], capture_output=True, text=True)
        assert process.returncode == 0, process.stderr
        # LLVM may emit the row separators after all values. Compare the entire
        # dump in storage order, and exclude simulator diagnostics around it.
        _, begin, dump = process.stdout.partition("==BEGIN DUMP_ARRAYS==")
        values, end, _ = dump.partition("==END   DUMP_ARRAYS==")
        assert begin and end and values.strip(), process.stdout
        return np.asarray(values.split(), dtype=dtype)

    np.testing.assert_allclose(
        run(test_file), run(reference_file), rtol=rtol, atol=atol
    )


@pytest.mark.parametrize(
    "operation, expected",
    [
        ("gemm", {"GEMM": 1, "TTOffloading": 6, "MAP": 2, "FOR": 4, "SEQUENTIAL": 6}),
        ("dot", {"DOT": 1, "TTOffloading": 10, "MAP": 6, "FOR": 1, "SEQUENTIAL": 1}),
    ],
)
def test_blas(operation, expected):
    runner = TestRunner(
        "BLAS",
        Path(__file__).parent / "tests" / "blas" / f"{operation}.c",
        "docc",
        "clang-21",
        ["-g", "-DDATA_TYPE_IS_s", "-O3", "-lblas"],
        "tenstorrent",
        [],
        partial(verify, dtype=np.float32, rtol=1e-3),
        sdfg_verification=SDFGVerification({"sdfgs": 1, **expected}),
    )
    runner.run()

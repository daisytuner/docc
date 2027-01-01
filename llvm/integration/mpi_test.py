"""Two-rank Open MPI regression tests. Put the built docc drivers on PATH."""

from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

import pytest

HERE = Path(__file__).resolve().parent


def run(args, cwd, timeout=60):
    return subprocess.run(
        args,
        cwd=cwd,
        env={**os.environ, "DOCC_TMP": str(cwd), "OMP_NUM_THREADS": "1"},
        check=True,
        timeout=timeout,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout


def mpi_calls(node):
    if isinstance(node, dict):
        if node.get("code") in ("MPI", "MPIInvoke"):
            yield node["callee_name"]
        for child in node.values():
            yield from mpi_calls(child)
    elif isinstance(node, list):
        for child in node:
            yield from mpi_calls(child)


def compare(tmp_path, sources, flags, *, cpp=False, args=(), yaml_sources=()):
    wrapper, driver = ("mpicxx", "docc-cpp") if cpp else ("mpicc", "docc")
    if not shutil.which(wrapper) or not shutil.which("mpirun"):
        pytest.skip("MPI runtime and compiler wrapper required")
    if "Open MPI" not in run([wrapper, "--showme:version"], tmp_path):
        pytest.skip("Requires Open MPI wrapper flags")
    compile_flags = shlex.split(run([wrapper, "--showme:compile"], tmp_path))
    link_flags = shlex.split(run([wrapper, "--showme:link"], tmp_path))
    objects = []
    if yaml_sources:
        # Keep miniFE's YAML constructor aliases out of the LLVM LTO link.
        run([wrapper, *flags, "-c", *yaml_sources], tmp_path)
        objects = [source.with_suffix(".o").name for source in yaml_sources]
    run([wrapper, *flags, *sources, *objects, "-o", "native"], tmp_path, 180)
    run(
        [
            driver,
            "-docc-tune=sequential",
            "-docc-save-temps",
            "-docc-dump-sdfg",
            *(["-docc-lower-invoke"] if cpp else []),
            *compile_flags,
            *flags,
            *sources,
            *objects,
            *link_flags,
            "-o",
            "compiled",
        ],
        tmp_path,
        600,
    )
    # A native fallback can also produce correct output. Require real MPI nodes.
    calls = Counter(
        name
        for path in tmp_path.rglob("*.scheduled.json")
        for name in mpi_calls(json.loads(path.read_text()))
    )
    assert calls
    results = [
        run(["mpirun", "-np", "2", f"./{binary}", *args], tmp_path)
        for binary in ("native", "compiled")
    ]
    return calls, results


def test_blocking_mpi(tmp_path):
    calls, results = compare(tmp_path, [HERE / "mpi/blocking.c"], ["-O2"])
    assert {
        "MPI_Send",
        "MPI_Recv",
        "MPI_Sendrecv",
        "MPI_Bcast",
        "MPI_Barrier",
        "MPI_Allreduce",
        "MPI_Reduce",
    } <= calls.keys()
    assert calls["MPI_Sendrecv"] == 3  # Two halo directions and the strided exchange.
    assert results[0].strip() == results[1].strip() == "sum=5750"


def test_minife_mpi(tmp_path):
    base = HERE / "tests/apps/miniFE"
    if not (base / "src/main.cpp").exists():
        pytest.skip("miniFE integration submodule required")
    calls, results = compare(
        tmp_path,
        [
            base / name
            for name in (
                "src/main.cpp",
                "utils/param_utils.cpp",
                "utils/utils.cpp",
                "utils/mytimer.cpp",
                "basic/BoxPartition.cpp",
            )
        ],
        [
            "-O2",
            "-fopenmp",
            "-DHAVE_MPI",
            "-DOMPI_SKIP_MPICXX",
            "-DMINIFE_SCALAR=double",
            "-DMINIFE_LOCAL_ORDINAL=int",
            "-DMINIFE_GLOBAL_ORDINAL=int",
            "-DMINIFE_CSR_MATRIX",
            *(f"-I{base / folder}" for folder in ("src", "utils", "fem")),
        ],
        cpp=True,
        args=("nx=8", "ny=8", "nz=8"),
        yaml_sources=[base / "src/YAML_Element.cpp", base / "src/YAML_Doc.cpp"],
    )
    assert "MPI_Allreduce" in calls or "MPI_Send" in calls
    residuals = []
    for result in results:
        match = re.search(r"Final Resid Norm:\s*(\S+)", result)
        assert match, result
        residuals.append(float(match.group(1)))
    assert residuals[1] == pytest.approx(residuals[0], rel=1e-6, abs=1e-12)

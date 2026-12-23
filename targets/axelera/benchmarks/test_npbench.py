import io
import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import npbench
import numpy as np
import pytest


def test_discovery_includes_nested_and_skipped_kernels_without_importing(tmp_path):
    for name in ("compute/test_compute.py", "deep_learning/softmax/test_softmax.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("raise RuntimeError('do not import during discovery')\n")
    assert set(npbench.discover(tmp_path)) == {"compute", "deep_learning/softmax"}


def test_smoke_profile_and_float_conversion_preserve_integer_algorithms():
    module = SimpleNamespace(PARAMETERS={"S": {"N": 2000, "TSTEPS": 800, "nu": 0.1}})
    assert npbench.parameters(module, "smoke", {"N": 61}) == {
        "N": 61,
        "TSTEPS": 2,
        "nu": 0.1,
    }
    assert module.PARAMETERS["S"]["N"] == 2000
    with pytest.raises(ValueError, match="unknown parameter"):
        npbench.parameters(module, "smoke", {"missing": 1})
    inputs = [np.arange(4, dtype=np.int64), np.float64(1.5), np.ones(4, np.float64), 7]
    converted = npbench.float_inputs(inputs, np.float32)
    assert converted[0].dtype == np.int64
    assert isinstance(converted[1], np.float32)
    assert converted[2].dtype == np.float32
    assert type(converted[3]) is int
    converted[0][0] = 100
    assert inputs[0][0] == 0


@pytest.mark.parametrize("numpy_backend", [False, True], ids=["axelera", "numpy"])
def test_individual_benchmark_gates_only_fresh_kernel_calls(
    tmp_path, monkeypatch, numpy_backend
):
    from docc.benchmarks.perf import PerfControl

    calls = []
    controls = []

    class Control(io.StringIO):
        def write(self, command):
            controls.append(command.strip())
            return super().write(command)

    perf = PerfControl(
        Control(), io.StringIO("ack\n" * 4), mode="control", verbose=False
    )
    monkeypatch.setattr(PerfControl, "from_env", lambda: perf)

    def kernel(alpha, x):
        calls.append((perf.active, type(alpha), x.dtype, x.copy()))
        x[:] += alpha

    inputs = [np.float32(1.5), np.ones(4, dtype=np.float32)]
    monkeypatch.setattr(
        npbench,
        "load_case",
        lambda *args: (SimpleNamespace(kernel=kernel), {"N": 4}, inputs),
    )

    def environment():
        assert not numpy_backend and not perf.active

    def compile(*args, output_folder):
        assert not numpy_backend and not perf.active
        assert output_folder == str(tmp_path / "build")
        return kernel

    monkeypatch.setattr(npbench, "check_environment", environment)
    monkeypatch.setattr(
        npbench, "axelera_program", lambda _: SimpleNamespace(compile=compile)
    )
    deepcopy = npbench.copy.deepcopy

    def copy_outside_measurement(value):
        assert not perf.active
        return deepcopy(value)

    monkeypatch.setattr(npbench.copy, "deepcopy", copy_outside_measurement)
    args = SimpleNamespace(
        cases=["compute"],
        size="smoke",
        param=[],
        numpy=numpy_backend,
        strict=False,
        runs=2,
        output=tmp_path,
    )
    assert npbench.benchmark_case(args) == 0
    assert controls == ["enable", "disable"] * 2
    assert [call[0] for call in calls] == [False, False, True, True]
    scalar = np.float64 if numpy_backend else np.float32
    assert all(call[1] is scalar and call[2] == scalar for call in calls[1:])
    for call in calls:
        np.testing.assert_array_equal(call[3], np.ones(4))
    np.testing.assert_array_equal(inputs[1], np.ones(4))


def test_manual_mode_writes_the_mean_time_of_fresh_warm_calls(tmp_path, monkeypatch):
    output = tmp_path / "runtime.csv"
    monkeypatch.setenv("DAISY_CI_MEASUREMENT_MODE", "manual")
    monkeypatch.setenv("DAISY_CI_RUNTIME_OUTPUT", str(output))
    monkeypatch.setenv("DOCC_MEASURE_WINDOW_US", "0")
    seen = []

    def kernel(x):
        seen.append(x.copy())
        x[:] += 1.0

    inputs = [np.ones(4)]
    monkeypatch.setattr(
        npbench,
        "load_case",
        lambda *args: (SimpleNamespace(kernel=kernel), {"N": 4}, inputs),
    )
    args = SimpleNamespace(
        cases=["compute"],
        size="smoke",
        param=[],
        numpy=True,
        strict=False,
        runs=1,
        output=tmp_path,
    )
    assert npbench.benchmark_case(args) == 0
    # The reference, the verified warm-up and at least three timed calls, each on the caller's values.
    assert len(seen) >= 5
    for values in seen:
        np.testing.assert_array_equal(values, np.ones(4))
    lines = output.read_text().splitlines()
    assert lines[-1] == "#### DAISYTUNER Marker ####"
    name, unit, value = lines[0].split(",")
    assert (name, unit) == ("duration_time", "s") and float(value) > 0


@pytest.mark.parametrize(
    "options",
    [
        ["polybench/gemm", "--numpy"],
        ["polybench/gemm", "polybench/atax", "--benchmark"],
        ["polybench/gemm", "--benchmark", "--worker"],
    ],
)
def test_individual_benchmark_rejects_invalid_modes(tmp_path, options):
    with pytest.raises(SystemExit) as error:
        npbench.main(options + ["--output", str(tmp_path)])
    assert error.value.code == 2


def test_parenthesized_initializer_returns_are_mapped_by_name():
    def initialize():
        array = np.ones(2)
        return (array,)

    values = initialize()
    mapped = npbench.named_returns(initialize, values)
    assert mapped["array"] is values[0]
    with pytest.raises(ValueError, match="arity"):
        npbench.named_returns(initialize, ())

    def expression():
        return np.ones(2)

    with pytest.raises(ValueError, match="variables"):
        npbench.named_returns(expression, expression())


@pytest.mark.parametrize(
    "actual,expected",
    [
        (np.ones((2, 1)), np.ones(2)),
        ([np.ones(2)], (np.ones(2),)),
        (np.array([np.inf]), np.array([1.0])),
        (np.array([-np.inf]), np.array([np.inf])),
        (np.array([np.nan]), np.array([np.inf])),
        (np.array([1.0]), np.array([1], dtype=np.int64)),
        (np.array(1.0), 1.0),
    ],
)
def test_verification_rejects_structure_and_nonfinite_mismatches(actual, expected):
    with pytest.raises(AssertionError):
        npbench.verify(actual, expected, [], [], 5, [])


def test_verification_checks_mutations_and_requires_an_accuracy_budget():
    expected = np.array([1.0, 0.5], dtype=np.float64)
    actual = expected.astype(np.float32)
    actual[0] += 2 * npbench.UNIT_ROUNDOFF
    observations = []
    assert npbench.verify(actual, expected, [], [], None, observations) == "unvalidated"
    assert observations[0]["roundings"] == 2
    assert npbench.verify(actual, expected, [], [], 3, []) == "pass"
    with pytest.raises(AssertionError, match="budget"):
        npbench.verify(None, None, [actual], [expected], 1, [])
    with pytest.raises(AssertionError, match="budget"):
        npbench.verify(np.array([1e-10]), np.array([0.0]), [], [], 5, [])
    assert npbench.verify(expected, expected, [], [], None, []) == "pass"


def test_composed_budget_checks_tuple_outputs_and_unchanged_arguments():
    a = np.ones((2, 2))
    p, r = np.ones(2), np.full(2, 0.125)
    budget = npbench.accuracy_budget("polybench/bicg", [a, p, r], "metis")
    expected = (r @ a, a @ p)
    actual = tuple(value.copy() for value in expected)
    actual[1][0] += 0.9 * budget["return[1]"] * npbench.UNIT_ROUNDOFF * 2
    assert npbench.verify(actual, expected, [a], [a], budget, []) == "pass"
    actual[1][0] += 0.2 * budget["return[1]"] * npbench.UNIT_ROUNDOFF * 2
    with pytest.raises(AssertionError, match=r"return\[1\].*budget"):
        npbench.verify(actual, expected, [a], [a], budget, [])
    with pytest.raises(AssertionError, match=r"argument\[0\].*budget"):
        npbench.verify(expected, expected, [a + 1e-6], [a], budget, [])


def test_composed_budget_accounts_for_cancellation_and_zero_output():
    a, b, x = np.ones((2, 2)), np.full((2, 2), 0.99), np.ones(2)
    positive = npbench.accuracy_budget(
        "polybench/gesummv", [1.0, 1.0, a, b, x], "metis"
    )
    cancelled = npbench.accuracy_budget(
        "polybench/gesummv", [1.0, -1.0, a, b, x], "metis"
    )
    assert cancelled["return"] > 100 * positive["return"]
    assert (
        npbench.accuracy_budget("polybench/gesummv", [1.0, -1.0, a, a, x], "metis")
        is None
    )


def test_composed_budget_leaves_unsupported_ranges_and_architectures_unvalidated():
    a, x = np.ones((2, 2)), np.ones(2)
    assert npbench.accuracy_budget("polybench/atax", [a, x], "unmeasured") is None


def test_gemver_budget_tracks_all_three_mutated_arguments():
    inputs = [1.5, 1.2, np.ones((2, 2)), *[np.ones(2) for _ in range(8)]]
    budget = npbench.accuracy_budget("polybench/gemver", inputs, "metis")
    expected = npbench.copy.deepcopy(inputs)
    alpha, beta, a, u1, v1, u2, v2, w, x, y, z = expected
    a += np.outer(u1, v1) + np.outer(u2, v2)
    x += (beta * y) @ a + z
    w += (alpha * a) @ x
    actual = npbench.copy.deepcopy(expected)
    for index in (2, 7, 8):
        actual[index].flat[0] += (
            0.9
            * budget[f"argument[{index}]"]
            * npbench.UNIT_ROUNDOFF
            * np.max(np.abs(expected[index]))
        )
    assert npbench.verify(None, None, actual, expected, budget, []) == "pass"
    actual[9][0] += 1e-6
    with pytest.raises(AssertionError, match=r"argument\[9\].*budget"):
        npbench.verify(None, None, actual, expected, budget, [])
    assert npbench.accuracy_budget("unknown", [a, x], "metis") is None
    for scale in (np.nan, np.inf, 2.0**-50, 2.0**30):
        assert (
            npbench.accuracy_budget("polybench/atax", [a * scale, x], "metis") is None
        )


def _shift_in_place(steps, x, h):
    for _ in range(steps):
        x[0, :] = 2.0
        x[1:, :] -= 0.5 * (h[1:, :] - h[:-1, :])


def test_executed_budget_follows_updates_in_place(monkeypatch):
    monkeypatch.setattr(npbench, "EXECUTED_BUDGETS", {"shift"})
    inputs = [
        3,
        np.linspace(1.0, 2.0, 12).reshape(3, 4),
        np.linspace(-1.0, 1.0, 12).reshape(3, 4),
    ]
    budget = npbench.accuracy_budget("shift", inputs, "metis", _shift_in_place)
    expected = npbench.copy.deepcopy(inputs)
    _shift_in_place(*expected)
    # The updated rows carry rounding errors; the filled row is exact and h is never written.
    assert budget["argument[1]"] > 0 and budget["argument[2]"] <= 1
    allowed = (
        budget["argument[1]"] * npbench.UNIT_ROUNDOFF * np.max(np.abs(expected[1]))
    )
    actual = npbench.copy.deepcopy(expected)
    actual[1][2, 3] += 0.9 * allowed
    assert npbench.verify(None, None, actual, expected, budget, []) == "pass"
    actual[1][2, 3] += 0.2 * allowed
    with pytest.raises(AssertionError, match=r"argument\[1\].*budget"):
        npbench.verify(None, None, actual, expected, budget, [])


def test_process_timeout_and_crash_are_distinct(tmp_path):
    code, timed_out = npbench.run_process(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        tmp_path / "timeout.log",
        0.1,
    )
    assert timed_out and code == -signal.SIGKILL
    code, timed_out = npbench.run_process(
        [
            sys.executable,
            "-c",
            "import os, signal; os.kill(os.getpid(), signal.SIGTERM)",
        ],
        tmp_path / "crash.log",
        5,
    )
    assert not timed_out and code == -signal.SIGTERM


def test_worker_cannot_pass_without_timings(tmp_path, monkeypatch):
    def incomplete_worker(command, log_path, timeout):
        folder = Path(command[command.index("--output") + 1])
        (folder / "result.json").write_text(
            json.dumps({"case": "compute", "status": "pass"})
        )
        return 0, False

    monkeypatch.setattr(npbench, "run_process", incomplete_worker)
    args = SimpleNamespace(output=tmp_path, size="smoke", runs=1, timeout=1, param=[])
    result = npbench.run_case("compute", args)
    assert result["status"] == "protocol_error"


@pytest.mark.parametrize(
    "code,timed_out,status", [(-9, True, "timeout"), (-15, False, "crash")]
)
def test_worker_failures_preserve_last_stage(tmp_path, code, timed_out, status):
    (tmp_path / "progress.json").write_text(
        json.dumps({"case": "compute", "stage": "compile"})
    )
    result = npbench.worker_result(tmp_path, "compute", code, timed_out, 1, 120)
    assert result["status"] == status
    assert result["stage"] == "compile"


@pytest.mark.parametrize("contents", ["{", "[]", "null"])
def test_malformed_worker_reports_are_infrastructure_errors(
    tmp_path, monkeypatch, contents
):
    def broken_worker(command, log_path, timeout):
        folder = Path(command[command.index("--output") + 1])
        (folder / "result.json").write_text(contents)
        return 0, False

    monkeypatch.setattr(npbench, "run_process", broken_worker)
    args = SimpleNamespace(output=tmp_path, size="smoke", runs=1, timeout=1, param=[])
    assert npbench.run_case("compute", args)["status"] == "protocol_error"


@pytest.mark.parametrize("strict,exit_code", [(False, 0), (True, 1)])
def test_survey_continues_after_failure_and_persists_reports(
    tmp_path, monkeypatch, strict, exit_code
):
    seen = []

    def run_case(case, args):
        seen.append(case)
        return {
            "case": case,
            "stage": "frontend" if case == "compute" else "done",
            "status": "frontend_error" if case == "compute" else "unvalidated",
            "log": f"{case}/stdout.log",
        }

    monkeypatch.setattr(npbench, "check_environment", lambda: None)
    monkeypatch.setattr(npbench, "run_case", run_case)
    command = ["compute", "deep_learning/softmax", "--output", str(tmp_path)]
    assert npbench.main(command + (["--strict"] if strict else [])) == exit_code
    assert seen == ["compute", "deep_learning/softmax"]
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["summary"] == {"frontend_error": 1, "unvalidated": 1}
    assert "unvalidated" in (tmp_path / "results.md").read_text()

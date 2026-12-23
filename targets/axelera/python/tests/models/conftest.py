import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("docc.pytorch")

from models.measure import RESULTS


@pytest.fixture(autouse=True)
def fresh_dynamo():
    torch.manual_seed(0)
    yield
    torch._dynamo.reset()


def _mib(value):
    return f"{value / 2**20:7.2f}" if value else "      -"


def _ratio(value):
    return f"{value:5.2f}" if value else "    -"


def pytest_terminal_summary(terminalreporter):
    if not RESULTS:
        return
    write = terminalreporter.write_line
    terminalreporter.section(
        "Qwen2.5-0.5B on Axelera: traffic against the I/O lower bounds (MiB)"
    )
    write(
        f"{'case':26s} {'s':>5s} {'error':>6s} | {'DDR':>7s} {'bound':>7s} {'ratio':>5s} | "
        f"{'L1':>7s} {'bound':>7s} {'ratio':>5s} | {'plan':>7s} {'ratio':>5s}"
    )
    for m in RESULTS.values():
        if m.modules != 1:
            write(
                f"{m.name:26s} {m.seconds:5.0f} {m.error:6.2%} | {m.modules} modules emitted"
            )
            continue
        write(
            f"{m.name:26s} {m.seconds:5.0f} {m.error:6.2%} | {_mib(m.ddr)} {_mib(m.bound_ddr)} {_ratio(m.ddr_ratio)} | "
            f"{_mib(m.l1)} {_mib(m.bound_l1)} {_ratio(m.l1_ratio)} | {_mib(m.planned_bytes)} {_ratio(m.plan_ratio)}"
        )

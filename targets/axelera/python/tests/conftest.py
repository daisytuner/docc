import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from docc.axelera import arch, device, register_docc_plugin
from traffic_testing import TrafficCheck

_LOCAL_SERVER = "http://localhost:8080/docc"
_DOCC_BACKEND = "https://docc-backend-1080482399950.europe-west1.run.app/docc"


def _planning_server():
    """The server docc requests plans from (see sdfg::scheduling::planning_rpc_context): SERVER in the file
    SDFG_PLAN_RPC_CONFIG names, else with a docc access token RPC_SERVER or the docc backend, else the local server.
    """
    config = os.environ.get("SDFG_PLAN_RPC_CONFIG")
    if config:
        with open(config) as file:
            return json.load(file).get("SERVER", _LOCAL_SERVER)
    token = (
        os.environ.get("DOCC_JOB_TOKEN")
        or os.environ.get("DOCC_ACCESS_TOKEN")
        or os.access(Path.home() / ".config" / "docc" / "token", os.R_OK)
        or os.access("/var/lib/daisytuner/session", os.R_OK)
    )
    if token:
        return os.environ.get("RPC_SERVER") or _DOCC_BACKEND
    return _LOCAL_SERVER


def pytest_sessionstart(session):
    """The modules run on a card of the generation the tests compile for (DOCC_AXELERA_ARCH, else Metis), and the
    scheduler plans them on the planning server: without either, the suite fails rather than skipping what it cannot
    run."""
    server = _planning_server()
    try:
        urllib.request.urlopen(f"{server}/ping", timeout=5)
    except urllib.error.HTTPError:
        pass  # it answers, if only to ask for the token
    except OSError as error:
        raise pytest.UsageError(
            f"no planning server at {server} ({error}): start one, see targets/axelera/README.md (Planning server)"
        )
    generation = arch()
    attached = device.cards()
    if not any(card_generation == generation for _, card_generation in attached):
        found = ", ".join(f"{name} ({g})" for name, g in attached) or "none"
        raise pytest.UsageError(
            f"no Axelera {generation} card (cards: {found}): the Axelera tests run every module on one"
        )


@pytest.fixture(autouse=True)
def axelera_target():
    register_docc_plugin()


@pytest.fixture
def traffic(tmp_path, monkeypatch):
    """Dumps what docc compiles in the test, so that ``traffic.check(expected)`` can compare the module's
    traffic with the plan and the I/O lower bounds; see traffic_testing.py."""
    folder = tmp_path / "docc"
    folder.mkdir()
    monkeypatch.setenv("DOCC_TMP", str(folder))
    flags = os.environ.get("DOCC_DEBUG")
    monkeypatch.setenv("DOCC_DEBUG", f"{flags};dump" if flags else "dump")
    return TrafficCheck(str(folder))

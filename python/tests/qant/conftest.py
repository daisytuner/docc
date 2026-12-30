from importlib.util import find_spec

import pytest


@pytest.fixture(scope="session", autouse=True)
def register_qant():
    if find_spec("docc.qant") is None:
        pytest.skip("Install docc-qant to run Q.ANT tests")

    from docc.qant import register_docc_plugin

    register_docc_plugin()

import pytest


@pytest.fixture
def toolkit_version():
    from docc.qant import toolkit_version

    return toolkit_version


def test_toolkit_version(toolkit_version):
    version = toolkit_version()
    assert version >= (2, 3)


def test_toolkit_version_env_override(monkeypatch, toolkit_version):
    monkeypatch.setenv("DOCC_QANT_TOOLKIT_VERSION", "2.3.1")
    assert toolkit_version() == (2, 3)

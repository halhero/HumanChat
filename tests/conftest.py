import pytest


@pytest.fixture(autouse=True)
def isolate_session_workspaces(monkeypatch, tmp_path):
    """Never create test sessions in the Windows user's real workspace tree."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

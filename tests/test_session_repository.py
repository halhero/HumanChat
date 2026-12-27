import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from human_chat.api.app import create_api
from human_chat.application import open_human_chat_application
from human_chat.session_models import SessionRecord, now_local
from human_chat.session_repository import JsonSessionRepository
from tests.application_settings import isolated_settings


def test_create_uses_unique_ids_and_persists_records(tmp_path):
    with open_human_chat_application(isolated_settings(tmp_path)) as app:
        first = app.create_session()
        second = app.create_session()
        assert app.get_session(first.id) == first
        assert app.get_session(second.id) == second

    assert first.id != second.id
    assert first.thread_id == first.id
    assert first.checkpoint_backend == "sqlite"
    root = tmp_path / "local" / "HumanChat" / "workspaces"
    assert set(root.iterdir()) == {root / first.id, root / second.id}
    assert all(not list(path.iterdir()) for path in root.iterdir())


@pytest.fixture
def client(tmp_path):
    api = create_api(isolated_settings(tmp_path), env_path=tmp_path / ".env")
    with TestClient(api, base_url="http://localhost", client=("127.0.0.1", 5000)) as http:
        assert http.post("/api/v1/settings/start").is_success
        yield http


@pytest.mark.parametrize("existing", [False, True])
def test_workspace_failure_never_publishes_a_session(client, tmp_path, monkeypatch, existing):
    url = "/api/v1/sessions"
    if existing:
        assert client.post(url).status_code == 201
    before = client.get(url).json()["sessions"]
    root = tmp_path / "local" / "HumanChat" / "workspaces"
    root.mkdir(parents=True, exist_ok=True)
    occupied = SessionRecord.create()
    target = root / occupied.id
    target.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(SessionRecord, "create", lambda: occupied)
        for _ in range(2):
            response = client.post(url)
            assert response.status_code == 500
            assert str(target) in response.json()["error"]["message"]
        assert target.is_dir()
        assert client.get(url).json()["sessions"] == before
    assert client.post(url).status_code == 201
    assert len(client.get(url).json()["sessions"]) == len(before) + 1


@pytest.mark.parametrize("occupied", [False, True])
def test_failed_publication_only_removes_own_empty_directory(
    client, tmp_path, monkeypatch, occupied, caplog,
):
    url = "/api/v1/sessions"
    original = client.post(url).json()
    root = tmp_path / "local" / "HumanChat" / "workspaces"
    records = tmp_path / "sessions"

    def fail_replace(self, target):
        assert target.parent == records
        if occupied:
            (root / target.stem / "keep.txt").write_text("keep", encoding="utf-8")
        raise PermissionError(13, "record locked")

    monkeypatch.setattr(Path, "replace", fail_replace)
    response = client.post(url)
    assert response.status_code == 500
    message = response.json()["error"]["message"]
    assert str(records) in message and "record locked" in message
    assert client.get(url).json()["sessions"] == [original]
    assert list(records.iterdir()) == [records / f"{original['id']}.json"]
    remaining = set(root.iterdir()) - {root / original["id"]}
    assert (root / original["id"]).is_dir()
    if occupied:
        directory, = remaining
        assert (directory / "keep.txt").read_text(encoding="utf-8") == "keep"
        assert "Could not remove newly created session workspace" in caplog.text
    else:
        assert not remaining


def test_save_does_not_mutate_caller_record(tmp_path):
    repository = JsonSessionRepository(tmp_path)
    session = SessionRecord.create()
    updated = session.model_copy(
        update={"message_count": 4, "updated_at": now_local()}
    )

    repository.save(updated)

    assert session.message_count == 0
    assert repository.load(updated.id).message_count == 4


def test_load_supplies_defaults_for_legacy_metadata(tmp_path):
    legacy_id = "20260728_120000"
    (tmp_path / f"{legacy_id}.json").write_text(
        json.dumps(
            {
                "id": legacy_id,
                "created_at": "2026-07-28T12:00:00+08:00",
                "updated_at": "2026-07-28T12:01:00+08:00",
                "message_count": 2,
            }
        ),
        encoding="utf-8",
    )
    repository = JsonSessionRepository(tmp_path)

    session = repository.load(legacy_id)

    assert session.thread_id == legacy_id
    assert session.checkpoint_backend == "legacy"
    assert session.recoverable


def test_load_rejects_path_traversal(tmp_path):
    repository = JsonSessionRepository(tmp_path)

    with pytest.raises(ValueError):
        repository.load("../outside")

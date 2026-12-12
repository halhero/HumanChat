from fastapi.testclient import TestClient

import human_chat.agent.graph as graph_module
from human_chat.api.app import create_api
from tests.application_settings import isolated_settings
from tests.model_fakes import FakeChatModel


def test_manual_memory_routes_are_not_exposed(monkeypatch, tmp_path):
    settings = isolated_settings(tmp_path)
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: FakeChatModel([]))
    with TestClient(create_api(settings, env_path=tmp_path / ".env"), base_url="http://localhost", client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/v1/settings/start").is_success
        assert not any("/memories" in path for path in client.get("/openapi.json").json()["paths"])
        assert client.get("/api/v1/memories").status_code == 404
        # A mounted frontend catch-all yields 405 for non-GET methods; API-only mode yields 404.
        assert client.post("/api/v1/memories", json={"text": "must-not-be-written"}).status_code in (404, 405)
        assert client.delete("/api/v1/memories/unknown").status_code in (404, 405)
        memory = client.app.state.human_chat_application._memory
        assert not memory.retriever.has_documents()

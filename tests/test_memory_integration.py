from contextlib import nullcontext
import asyncio
import json
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

import human_chat.application as application_module
import human_chat.graph as graph_module
import human_chat.mcp_provider as mcp
from human_chat.api.app import create_api
from human_chat.config import Settings
from human_chat.tool_provider import RegisteredTool, ToolPolicy, ToolRegistry
from tests.test_graph import FakeChatModel, discover, stub_embeddings


def isolated_settings(tmp_path):
    return Settings(openai_api_key="isolated-placeholder", memory_semantic_enabled=False,
        memory_extraction_enabled=False, session_dir=tmp_path / "sessions", memory_path=tmp_path / "memory.sqlite",
        checkpoint_path=tmp_path / "checkpoint.sqlite")


def test_http_tool_review_restart_preserves_tool_only_contract(monkeypatch, tmp_path):
    calls = []

    @tool
    def protected_action(value: str) -> str:
        """Execute an isolated test action."""
        calls.append(value)
        return "done"

    registry = ToolRegistry([RegisteredTool(protected_action, "isolated", ToolPolicy(read_only=True, requires_confirmation=True))])
    monkeypatch.setattr(application_module, "open_tool_registry", lambda settings: nullcontext(registry))
    stub_embeddings(monkeypatch)
    model = FakeChatModel([discover("执行验证操作"), AIMessage(content="", tool_calls=[{"name": "protected_action", "args": {"value": "synthetic"},
        "id": "protected-call", "type": "tool_call"}]), AIMessage(content="已完成")])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    settings = isolated_settings(tmp_path)
    with TestClient(create_api(settings, env_path=tmp_path / ".env"), base_url="http://localhost", client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/v1/settings/start").is_success
        assert client.get("/api/v1/health").status_code == 200
        remote = TestClient(client.app, client=("192.0.2.42", 5010))
        try:
            assert remote.get("/api/v1/settings").status_code == 403
            assert remote.get("/api/v1/health").is_success
            assert remote.get("/api/v1/sessions").is_success
        finally:
            remote.close()
        session_id = client.post("/api/v1/sessions").json()["id"]
        response = client.post(f"/api/v1/sessions/{session_id}/turns", json={"message": "执行验证操作"})
        assert "review.required" in response.text and "turn.completed" not in response.text
        assert calls == []
    with TestClient(create_api(settings, env_path=tmp_path / ".env"), base_url="http://localhost", client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/v1/settings/start").is_success
        pending = client.get(f"/api/v1/sessions/{session_id}/turn").json()
        assert pending["status"] == "awaiting_review" and pending["review"]["kind"] == "tool"
        turn_id = pending["id"]
        assert client.post(f"/api/v1/turns/{turn_id}/decision",
            json={"decision": "approve", "selected_item_ids": ["memory-0"]}).status_code == 422
        response = client.post(f"/api/v1/turns/{turn_id}/decision", json={"decision": "approve"})
        assert response.status_code == 200 and "message.completed" in response.text and "turn.completed" in response.text
        assert "memory.saved" not in response.text and calls == ["synthetic"]
        assert len(model.understanding_calls) == 1
        messages = client.get(f"/api/v1/sessions/{session_id}").json()["messages"]
        assert [(message["role"], message["content"]) for message in messages] == [
            ("user", "执行验证操作"),
            ("assistant", "已完成"),
        ]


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


@pytest.mark.parametrize("outcome", ["reject_loading", "approve_ready", "failed", "missing", "collision", "legacy"])
def test_mcp_review_reopens_from_sqlite_and_resumes_only_original_calls(monkeypatch, tmp_path, outcome):
    executed = []
    def proxy(name, owner):
        @tool(name)
        def run(token: str) -> str:
            """Perform a fixture action."""
            executed.append((owner, token))
            return owner
        return run

    sources = ("docs", "docs_search", "audit")
    finished = {n: Event() for n in sources}
    release = Event()
    restarted = False
    attempts = []
    async def fetch(self, name, connection, client):
        if name == "audit":
            return [proxy("audit_send", "audit")]
        if name == "docs_search":
            return [proxy("docs_search_files", "wrong")] if restarted and outcome in {"collision", "legacy"} else []
        if restarted:
            attempts.append(name)
            assert await asyncio.to_thread(release.wait, 10)
            if outcome == "failed":
                raise ConnectionError("fixture offline")
            if outcome == "missing":
                return []
        return [proxy("docs_search_files", "docs")]

    finish = ToolRegistry.finish_discovery
    def observe(registry, source):
        finish(registry, source)
        finished[source.removeprefix("mcp:")].set()

    sleep = asyncio.sleep
    async def skip_retry_delay(seconds, *args, **kwargs):
        return await sleep(0 if seconds == 10 else seconds, *args, **kwargs)

    monkeypatch.setattr(ToolRegistry, "finish_discovery", observe)
    monkeypatch.setattr(mcp, "_load_mcp_client_class", lambda: object)
    monkeypatch.setattr(mcp.McpToolProvider, "_discover_tools", fetch)
    monkeypatch.setattr(mcp.asyncio, "sleep", skip_retry_delay)
    monkeypatch.setattr(application_module, "create_embeddings", lambda s: SimpleNamespace(
        embed_documents=lambda texts: [[1, 0] if t == "remote" or t.startswith(("docs_search_files:", "audit_send:"))
                                       else [0, 1] for t in texts]))
    model = FakeChatModel([discover("remote"), AIMessage(content="", tool_calls=[
        {"name": n, "id": n, "args": {"token": "test-secret"}} for n in ("docs_search_files", "audit_send")]),
        AIMessage(content="done")])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    config = tmp_path / "servers.json"
    config.write_text(json.dumps({"servers": {n: {"connection": {"transport": "stdio", "command": "fixture",
                                         "args": []}} for n in sources}}))
    settings = isolated_settings(tmp_path).model_copy(update={"mcp_config_path": config, "mcp_enabled": True})
    if outcome == "legacy":
        # Produce the original HITL action payload (args, name, description only).
        from human_chat.tool_discovery import _BoundToolReview, HumanInTheLoopMiddleware
        monkeypatch.setattr(_BoundToolReview, "_create_action_and_config",
                            HumanInTheLoopMiddleware._create_action_and_config)
    def client():
        return TestClient(create_api(settings, env_path=tmp_path / ".env"),
                          base_url="http://localhost", client=("127.0.0.1", 5000))

    with client() as http:
        assert http.post("/api/v1/settings/start").is_success
        assert all(event.wait(3) for event in finished.values())
        sid = http.post("/api/v1/sessions").json()["id"]
        stream = http.post(f"/api/v1/sessions/{sid}/turns", json={"message": "remote"})
        assert "review.required" in stream.text and "test-secret" not in stream.text
        assert not executed
    restarted = True
    for event in finished.values():
        event.clear()
    with client() as http:
        try:
            assert http.post("/api/v1/settings/start").is_success
            assert finished["audit"].wait(3) and finished["docs_search"].wait(3)
            pending = http.get(f"/api/v1/sessions/{sid}/turn").json()
            first, other = pending["review"]["items"]
            if outcome == "legacy":
                assert first["availability"] == other["availability"] == "unknown"
                assert first["title"] == "docs_search_files" and first["details"] == {"token": "[REDACTED]"}
                assert http.post(f"/api/v1/turns/{pending['id']}/decision",
                                 json={"decision": "approve"}).status_code == 400
                assert not executed
                return
            assert (first["title"], first["availability"], first["details"]) == (
                "docs_search_files", "recovering", {"token": "[REDACTED]"})
            assert other["availability"] == "ready"
            decision_url = f"/api/v1/turns/{pending['id']}/decision"
            def decide(first_choice):
                return http.post(decision_url, json={"items": [
                    {"id": other["id"], "decision": "approve"}, {"id": first["id"], "decision": first_choice}]})
            assert decide("approve").status_code == 400
            assert http.post(decision_url, json={"items": [{"id": other["id"], "decision": "approve"}]}).status_code == 400
            assert not executed
            if outcome == "reject_loading":
                result = decide("reject")
            else:
                release.set()
                assert finished["docs"].wait(3)
                status = http.get(f"/api/v1/turns/{pending['id']}").json()["review"]["items"][0]["availability"]
                assert status == ("ready" if outcome == "approve_ready" else "unavailable")
                if status == "unavailable":
                    assert decide("approve").status_code == 400 and not executed
                result = decide("approve" if status == "ready" else "unavailable")
            assert result.is_success and "turn.completed" in result.text
            assert sorted(executed) == sorted([("audit", "test-secret")] +
                ([("docs", "test-secret")] if outcome == "approve_ready" else []))
            feedback = next(msg for call in model.calls for msg in call if isinstance(msg, ToolMessage)
                            and msg.tool_call_id == "docs_search_files")
            if outcome == "reject_loading":
                assert "用户拒绝" in feedback.content
            elif outcome != "approve_ready":
                assert "工具不可用，未执行" in feedback.content and feedback.status == "error"
            if outcome == "failed":
                assert len(attempts) == 2
        finally:
            release.set()

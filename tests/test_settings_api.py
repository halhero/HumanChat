import base64
import json
import os
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from threading import Thread

import pytest
from fastapi.testclient import TestClient

from human_chat import settings_editor
from human_chat.api.app import create_api
from human_chat.api.routes import settings as routes
from human_chat.character import load_character
from human_chat.config import Settings
from human_chat.mcp_config import McpServerConfig, resolve_mcp_connection
from human_chat.voice import resources


URL = "/api/v1/settings"


@pytest.fixture
def files(tmp_path):
    character = tmp_path / "character.yaml"
    character.write_text("id: test\nname: Test\nsystem_prompt: Chat\ntts:\n  prompt_lang: en\n")
    env = tmp_path / ".env"
    env.write_text("# keep\nOPENAI_API_KEY='fixture-secret' # keep inline\nOTHER=value\n")
    return Settings(character_path=character), env


def client(files, *, peer="127.0.0.1"):
    settings, env = files
    return TestClient(create_api(settings, env_path=env), base_url="http://localhost",
                      client=(peer, 10000))


def test_gate_retry_single_start_and_restart_only_prefs(files, monkeypatch):
    opened = []

    @contextmanager
    def open_resources(settings, *, character):
        opened.append(settings)
        if len(opened) == 1:
            raise RuntimeError("sensitive provider details")
        assert character.reply_language == "zh" and character.tts.text_lang == "ja"
        yield object()
        opened.append("closed")

    monkeypatch.setattr(import_module("human_chat.api.app"), "open_human_chat_application", open_resources)
    with client(files) as api:
        snap = api.get(URL)
        assert not opened and "fixture-secret" not in snap.text
        assert snap.json()["configured_keys"] == {"openai_api_key": True, "stt_api_key": False}
        assert snap.json()["values"]["llm_model"] == ""
        assert snap.json()["values"]["stt_provider"] == "dashscope"
        assert snap.json()["values"]["stt_model"] == "qwen3-asr-flash"
        assert snap.json()["values"]["stt_base_url"] == ""
        assert snap.json()["active"] is None
        assert api.get("/api/v1/sessions").status_code == 503
        assert api.get(URL + "/mcp-status").status_code == 503
        failed = api.post(URL + "/start", json={"auto_speak": True})
        assert failed.status_code == 503 and "sensitive" not in failed.text
        assert not api.get(URL).json()["running"]
        started = api.post(URL + "/start", json={"llm_model": "fresh", "avatar": "nanami",
                                                "reply_language": "zh", "text_lang": "ja"})
        assert started.json()["running"] and opened[1].llm_model == "fresh"
        assert started.json()["active"] == {"avatar": "nanami", "auto_speak": True,
                                            "reply_language": "zh", "text_lang": "ja"}
        assert api.post(URL + "/start").is_success and len(opened) == 2
        saved = api.patch(URL, json={"llm_model": "next", "auto_speak": False}).json()
        assert saved["values"]["llm_model"] == "next" and api.app.state.settings.llm_model == "fresh"
        assert saved["values"]["auto_speak"] is False and saved["active"]["auto_speak"] is True
    assert opened[-1] == "closed"


@pytest.mark.parametrize("headers", [{"Origin": "http://localhost:9999"}, {"Origin": "null"},
                                      {"Origin": "https://remote.test"}, {"Host": "remote.test"}])
def test_settings_require_trusted_local_origin(files, headers):
    with client(files) as api:
        assert api.get(URL, headers=headers).status_code == 403
        assert api.patch(URL, headers=headers, json={}).status_code == 403
        assert api.post(URL + "/test/chat", headers=headers, json={}).status_code == 403
        assert api.get(URL, headers={"Origin": "http://localhost:5173"}).is_success
    with client(files, peer="192.0.2.5") as api:
        assert api.get(URL).status_code == 403


def test_independent_keys_changed_destinations_and_draft_tests(files, monkeypatch):
    _, env = files
    calls = []
    monkeypatch.setattr(routes, "probe", lambda kind, settings, char: calls.append((kind, settings)))
    with client(files) as api:
        chat = {"llm_base_url": "https://new.test/v1"}
        assert api.post(URL + "/test/chat", json=chat).status_code == 422
        assert api.post(URL + "/start", json=chat).status_code == 422
        assert api.patch(URL, json=chat).status_code == 422
        assert not calls
        assert api.post(URL + "/test/chat", json={**chat, "openai_api_key": "fresh"}).is_success
        assert calls[0][1].openai_api_key == "fresh" and "new.test" not in env.read_text()
        assert api.patch(URL, json={"openai_api_key": "new'chat", "stt_api_key": "asr"}).is_success
        assert " # keep inline" in env.read_text() and "OTHER=value" in env.read_text()
        assert api.post(URL + "/test/stt", json={"stt_provider": "openai"}).status_code == 422
        assert api.post(URL + "/test/stt", json={}).is_success
        assert calls[-1][1].stt_api_key == "asr" and not calls[-1][1].openai_api_key
        assert api.post(URL + "/test/chat", json={}).is_success and calls[-1][1].openai_api_key == "new'chat"
        assert "new'chat" not in api.get(URL).text


def test_environment_precedence_and_repairable_prefill(files, monkeypatch):
    base, env = files
    env.write_text(env.read_text() + "HUMANCHAT_STT_PROVIDER=typo\n")
    monkeypatch.setenv("OPENAI_API_KEY", "process-only")
    monkeypatch.setenv("HUMANCHAT_CHARACTER_PATH", str(base.character_path))
    with client((None, env)) as api:
        snap = api.get(URL).json()
        assert snap["values"]["stt_provider"] == "typo" and "openai_api_key" in snap["environment_fields"]
        monkeypatch.setattr(routes, "probe", lambda kind, settings, char: None)
        assert api.post(URL + "/test/chat", json={}).is_success
        assert api.patch(URL, json={"openai_api_key": "ignored"}).status_code == 422
        assert api.patch(URL, json={"stt_provider": "openai"}).is_success
    with client(files) as api:
        assert api.app.state.settings_editor.values["openai_api_key"] == "fixture-secret"


def test_failed_profile_write_keeps_env_and_discards_upload(files, monkeypatch):
    base, env = files
    old = env.read_bytes()
    write = settings_editor.replace_file

    def fail_profile(path, data):
        if path == base.character_path:
            raise OSError("test")
        write(path, data)

    monkeypatch.setattr(settings_editor, "replace_file", fail_profile)
    with client(files) as api:
        result = api.patch(URL, json={"openai_api_key": "unsaved", "reference_audio": "YWJj",
                                      "reference_audio_name": "ref.wav"})
        assert result.status_code == 500 and result.json()["error"]["code"] == "settings_save_failed"
        assert env.read_bytes() == old and not list((env.parent / "data/reference_audio").iterdir())


def test_mcp_expansion_preserves_file_and_environment_precedence(files, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    base, env = files
    env.write_text(env.read_text() + "TEST_BASE=file\nTEST_MCP_LINK=${TEST_BASE}\n")
    monkeypatch.setenv("TEST_BASE", "process")
    form = settings_editor.SettingsEditor(env, base)
    settings, *_ = form.prepare({})
    server = McpServerConfig(connection={"transport": "stdio", "command": "unused", "args": [],
                                         "env": {"TOKEN": "${OPENAI_API_KEY}"}})

    def resolved():
        return resolve_mcp_connection("test", server, env.parent,
                                      environment=settings.mcp_environment())["env"]["TOKEN"]

    assert resolved() == "fixture-secret"
    assert settings.mcp_environment()["TEST_MCP_LINK"] == "process"
    assert "TEST_MCP_LINK" not in os.environ
    monkeypatch.setenv("OPENAI_API_KEY", "process-only")
    assert resolved() == "process-only"


def test_all_three_probes_make_only_the_selected_request(files):
    calls = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["content-length"]))
            calls.append((self.path, self.headers.get("Authorization"), data))
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav" if self.path == "/tts" else "application/json")
            self.end_headers()
            self.wfile.write({
                "/v1/chat/completions": b'{"choices":[{"message":{"role":"assistant","content":"Hi"}}]}',
                "/v1/audio/transcriptions": b'{"text":""}', "/tts": b"fixture audio",
            }[self.path])

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server, client(files) as api:
        service = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            assert api.post(URL + "/test/chat", json={"llm_base_url": service + "/v1",
                            "openai_api_key": "draft-chat", "llm_model": "test-chat"}).is_success
            assert api.post(URL + "/test/stt", json={"stt_base_url": service + "/v1",
                            "stt_api_key": "draft-stt", "stt_provider": "openai"}).is_success
            assert api.post(URL + "/test/tts", json={"tts_service_url": service,
                            "ref_audio_path": "fixture.wav", "prompt_text": "Test"}).is_success
        finally:
            server.shutdown()
            thread.join()
        assert [(p, key) for p, key, _ in calls] == [
            ("/v1/chat/completions", "Bearer draft-chat"),
            ("/v1/audio/transcriptions", "Bearer draft-stt"), ("/tts", None),
        ]
        assert json.loads(calls[0][2])["model"] == "test-chat"
        assert b"silence.wav" in calls[1][2]
        assert json.loads(calls[2][2])["ref_audio_path"] == "fixture.wav"
        assert not api.get(URL).json()["running"] and "draft-" not in files[1].read_text()


def test_provider_rejections_are_actionable_without_returning_provider_body(files):
    class Rejected(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"private-fixture-detail"}}')

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Rejected) as server, client(files) as api:
        origin = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            chat = {"llm_base_url": origin + "/v1", "openai_api_key": "draft"}
            stt = {"stt_base_url": origin + "/v1", "stt_api_key": "draft"}
            tts = {"tts_service_url": origin, "ref_audio_path": "sample.wav", "prompt_text": "test"}
            for code, kind, payload, expected in [
                (401, "chat", chat, "身份验证"), (404, "chat", chat, "模型 ID"),
                (429, "stt", stt, "限制了请求"), (400, "tts", tts, "已连接到 TTS"),
            ]:
                result = api.post(URL + "/test/" + kind, json=payload)
                assert result.status_code == 502 and expected in result.json()["error"]["message"]
                assert str(code) in result.text and "private-fixture-detail" not in result.text
        finally:
            server.shutdown()
            thread.join()


def test_safe_upload_preset_and_partial_voice(files, monkeypatch, tmp_path):
    base, _ = files
    assert resources.create_stt_service(Settings(openai_api_key="chat-only")) is None
    with resources.open_voice_resource(Settings(tts_auto_start=True), load_character(base.character_path)) as voice:
        assert voice.tts is None and voice.stt is None
    uploads = []

    def probe(kind, settings, character):
        path = Path(character.tts.ref_audio_path)
        assert path.read_bytes() == b"fixture audio"
        uploads.append(path)

    monkeypatch.setattr(routes, "probe", probe)
    monkeypatch.setattr(settings_editor, "PROJECT_ROOT", tmp_path)
    presets = tmp_path / "web/src/assets/avatars"
    presets.mkdir(parents=True)
    (presets / "sample.png").touch()
    payload = {"reference_audio": base64.b64encode(b"fixture audio").decode(), "reference_audio_name": "../../evil.wav"}
    with client(files) as api:
        assert api.patch(URL, json={"avatar": "../sample"}).status_code == 422
        assert api.patch(URL, json={"avatar": "sample"}).is_success
        assert api.post(URL + "/test/tts", json=payload).is_success
        assert not uploads[0].exists() and not load_character(base.character_path).tts.ref_audio_path
        assert api.patch(URL, json={**payload, "reference_audio": "!"}).status_code == 422
        result = api.patch(URL, json=payload).json()
        path = Path(result["values"]["ref_audio_path"])
        assert path.parent == tmp_path / "data/reference_audio" and path.name != "evil.wav"
        assert path.read_bytes() == b"fixture audio"

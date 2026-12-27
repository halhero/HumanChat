import asyncio
import json
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient

from human_chat.api.errors import install_exception_handlers
from human_chat.api.routes import assistant_voice as route
from human_chat.config import Settings
from human_chat.voice import realtime
from human_chat.voice import measure_speaker
from human_chat.voice.speaker import Calibration, OwnerSpeaker


@pytest.fixture
def client(tmp_path):
    app = FastAPI()
    install_exception_handlers(app)
    app.include_router(route.router)
    app.state.settings = Settings(stt_provider="dashscope", stt_api_key="speech-only")
    app.state.conversation_service = None
    app.state.owner_speaker = OwnerSpeaker(tmp_path)
    return TestClient(app, base_url="http://localhost", client=("127.0.0.1", 12345))


def test_setup_before_start_no_replacement(client, monkeypatch):
    speaker = client.app.state.owner_speaker
    vector = np.array([1, 0], dtype=np.float32)
    monkeypatch.setattr(speaker, "embedding", Mock(return_value=vector))
    monkeypatch.setattr(speaker, "load", Mock())
    assert client.post("/voice/speaker/test").is_success
    speaker.load.assert_called_once()
    raw = dict(content=b"ab", headers={"Content-Type": "application/octet-stream"})
    assert client.post("/voice/speaker/test", **raw).is_success
    assert not speaker.template.exists()
    assert client.post("/voice/speaker/enroll", **raw).is_success
    assert client.post("/voice/speaker/enroll", **raw).status_code == 409
    assert np.array_equal(np.load(speaker.template), vector)
    assert client.get("/voice/speaker/status").json() == {"enrolled": True, "ready": False}
    speaker.calibration = None
    assert not speaker.verify(b"ab", final=True)


def test_personal_trial_thresholds(tmp_path, monkeypatch):
    speaker = OwnerSpeaker(tmp_path)
    assert speaker.calibration.prefix_samples == 19_200
    np.save(speaker.template, [1.0, 0.0])
    for cosine, accepted in [(0.499, False), (0.50, True)]:
        embedding = np.array([cosine, np.sqrt(1 - cosine**2)])
        monkeypatch.setattr(speaker, "embedding", Mock(return_value=embedding))
        for final in (False, True):
            assert speaker.verify(b"ab", final=final) is accepted


def test_concurrent_first_enrollment_publishes_one_complete_template(tmp_path, monkeypatch):
    speaker = OwnerSpeaker(tmp_path)
    barrier = Barrier(2, timeout=5)
    def embedding(pcm):
        barrier.wait()
        return np.array([pcm[0]], dtype=np.float32)
    def enroll(pcm):
        try:
            speaker.enroll(pcm)
            return pcm[0]
        except FileExistsError:
            return None
    monkeypatch.setattr(speaker, "embedding", embedding)
    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [n for n in pool.map(enroll, [b"aa", b"bb"]) if n is not None]
    assert len(winners) == 1 and np.load(speaker.template).tolist() == winners


@pytest.mark.parametrize("headers", [{"Host": "not-local.test"}, {"Origin": "https://elsewhere.test"},
                                     {"Origin": "http://localhost:19191"}])
def test_local_guards(client, headers):
    assert client.get("/voice/speaker/status", headers=headers).status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("ws://localhost/voice/listen", headers=headers):
            pass


def setup_ready(client, monkeypatch):
    state = client.app.state
    speaker = state.owner_speaker
    speaker.calibration = Calibration(1280, 0.8, 0.9)  # 80 ms synthetic fixture
    speaker.model.touch()
    speaker.template.touch()
    monkeypatch.setattr(speaker, "load", Mock())
    state.conversation_service = object()
    monkeypatch.setattr(route, "find_spec", lambda _: True)
    return state


def test_readiness_requires_confirmed_key_provider_and_calibration(client, monkeypatch):
    state = setup_ready(client, monkeypatch)
    def ready():
        return client.get("/voice/speaker/status").json()["ready"]
    assert ready()
    state.settings.stt_base_url = "https://custom.example/v1"
    assert not ready()
    state.settings.stt_base_url = ""
    state.settings.stt_provider = "openai"
    assert not ready()
    state.settings.stt_provider = "dashscope"
    state.settings.openai_api_key = "chat-only"
    state.settings.stt_api_key = " "
    assert not ready()
    state.settings.stt_api_key = "speech"
    state.owner_speaker.calibration = None
    assert not ready()


@pytest.mark.parametrize("query", ["?turn_id=t&item_id=paused", "?turn_id=t", "?item_id=paused"])
def test_old_review_socket_never_becomes_chat_or_a_decision(client, monkeypatch, query):
    setup_ready(client, monkeypatch)
    listen = AsyncMock(return_value="同意")
    monkeypatch.setattr(route, "verified_text", listen)
    with client.websocket_connect("ws://localhost/voice/listen" + query,
                                  headers={"Origin": "http://localhost"}) as ws:
        packet = ws.receive_json()
        assert packet["type"] == "error" and "审批" in packet["text"]
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    listen.assert_not_awaited()


@pytest.mark.parametrize("outcome", ["normal", "short", "click_only", "odd", "prefix", "final",
                                    "partial_only", "spoof"])
def test_one_utterance(client, monkeypatch, outcome):
    state = setup_ready(client, monkeypatch)
    checks, uploads = [], []
    def verify(pcm, *, final):
        checks.append((pcm, final))
        return outcome != ("final" if final else "prefix")
    monkeypatch.setattr(state.owner_speaker, "verify", verify)

    async def transcribe(key, frames, partial):
        assert key == "speech-only"
        async for frame in frames:
            uploads.append(frame)
        await partial("draft")
        if outcome == "partial_only":
            raise realtime.ListenError("no final")
        return "finished words"
    monkeypatch.setattr(realtime, "transcribe", transcribe)
    lead = b"xy" * 320 + bytes(640 * 5)
    speech = b"ab" * 1280
    tail = b"gh" * 320
    with client.websocket_connect("ws://localhost/voice/listen",
                                  headers={"Origin": "http://localhost"}) as ws:
        if outcome == "spoof":
            ws.send_text('{"verified":true}')
        else:
            ws.send_bytes(b"a" if outcome == "odd" else lead)
            if outcome == "short":
                ws.send_bytes(speech[:1920])
            elif outcome not in ("click_only", "odd"):
                ws.send_bytes(speech[:200])
                ws.send_bytes(speech[200:])
                ws.send_bytes(tail)
            ws.send_text("finish")
        packet = ws.receive_json()
        if outcome in ("normal", "partial_only", "final"):
            assert packet == {"type": "partial", "text": "draft"}
            packet = ws.receive_json()
        if outcome == "normal":
            assert packet == {"type": "final", "text": "finished words"}
        else:
            assert packet["type"] == "error"
        if outcome == "short":
            assert "尚未比对" in packet["text"] and not checks
        if outcome == "click_only":
            assert "没有检测到持续发声" in packet["text"] and not checks
        if outcome in ("short", "click_only", "odd", "prefix", "spoof"):
            assert not uploads
        else:
            assert b"".join(uploads) == lead + speech + tail
            assert checks[0] == (speech, False)
            if outcome != "partial_only":
                assert checks[1:] == [(lead + speech + tail, True)]


def test_disconnect_without_finish_never_completes_transcription(client, monkeypatch):
    state = setup_ready(client, monkeypatch)
    monkeypatch.setattr(state.owner_speaker, "verify", lambda *a, **k: True)
    async def stream(key, frames, partial):
        async for frame in frames:
            await partial("draft")
        pytest.fail("A disconnect must not be treated as finish")
    monkeypatch.setattr(realtime, "transcribe", stream)
    with client.websocket_connect("ws://localhost/voice/listen",
                                  headers={"Origin": "http://localhost"}) as ws:
        ws.send_bytes(b"ab" * 1280)
        assert ws.receive_json()["type"] == "partial"


@pytest.mark.parametrize("tail,is_final", [("done", True), ("draft", False)])
def test_provider_requires_finished_sentences(monkeypatch, tail, is_final):
    transport = pytest.importorskip("websockets.asyncio.client")
    class Provider:
        def __init__(self):
            self.events = iter(["task-started", "result-generated", "task-finished"])
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def send(self, data):
            if isinstance(data, str):
                self.task_id = json.loads(data)["header"]["task_id"]
        async def recv(self):
            return json.dumps({
                "header": {"task_id": self.task_id, "event": next(self.events)},
                "payload": {"output": {"sentence": {"text": tail, "sentence_end": is_final}}},
            })
    monkeypatch.setattr(transport, "connect", lambda *a, **k: Provider())
    async def frames():
        yield b"ab"
    run = realtime.transcribe("test", frames(), AsyncMock())
    if is_final:
        assert asyncio.run(run) == tail
    else:
        with pytest.raises(realtime.ListenError):
            asyncio.run(run)


def test_offline_measurement_with_local_camplus(tmp_path, monkeypatch, capsys):
    pytest.importorskip("sherpa_onnx")
    if not OwnerSpeaker().model.is_file():
        pytest.skip("Local optional CAM++ model not installed")
    files = []
    for name, hz, samples in (("enroll", 180, 32000), ("owner", 220, 32000),
                              ("other", 250, 1000)):
        path = tmp_path / f"{name}.wav"
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            tone = 4096 * np.sin(2 * np.pi * hz * np.arange(samples) / 16000)
            f.writeframes(tone.astype("<i2").tobytes())
        files.append(str(path))
    monkeypatch.setattr(sys, "argv", ["measure_speaker", "--enrollment", files[0],
                        "--owner", files[1], "--other", files[2], "--prefix-ms", "1000",
                        "--cutoffs", "0", "0"])
    measure_speaker.main()
    owner, owners, other, others = map(json.loads, capsys.readouterr().out.splitlines())
    assert np.isfinite(owner["prefix"]) and np.isfinite(owner["final"])
    assert other["prefix"] is None and not other["accepted"]
    assert owners["trials"] == others["trials"] == 1

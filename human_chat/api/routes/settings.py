"""HTTP endpoints for local settings, startup confirmation and provider probes."""

import base64
import io
import json
import tempfile
import wave
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, Request
from openai import APIConnectionError, APIStatusError, APITimeoutError
from starlette.concurrency import run_in_threadpool

from human_chat.api.errors import ApiError
from human_chat.api.dependencies import HumanChatApplicationDependency, require_local_request
from human_chat.logging_config import get_logger
from human_chat.voice.http import should_trust_environment_proxy
from human_chat.voice.resources import create_stt_service, create_tts_service
from human_chat.voice.stt import EmptyTranscript, SpeechRecognitionError
from human_chat.voice.tts import SpeechSynthesisError


MAX_AUDIO = 16 * 1024 * 1024
PROBE_LABELS = {"chat": "聊天模型", "stt": "语音识别", "tts": "TTS"}
logger = get_logger(__name__)


def invalid(message):
    return ApiError(422, "invalid_settings", message)


router = APIRouter(prefix="/settings", tags=["settings"], dependencies=[Depends(require_local_request)])


@router.get("/mcp-status")
def get_mcp_status(application: HumanChatApplicationDependency):
    return application.mcp_startup_snapshot()


def settings_snapshot(state):
    return {**state.settings_editor.public_configuration(),
            "running": state.human_chat_application is not None, "active": state.active_preferences}


async def read_edits(request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 4 * ((MAX_AUDIO + 2) // 3) + 65536:
            raise ApiError(413, "too_large", "Reference audio is too large.")
        data.extend(chunk)
    try:
        edits = json.loads(data) if data else {}
    except (ValueError, RecursionError):
        raise invalid("Invalid settings JSON.") from None
    if not isinstance(edits, dict):
        raise invalid("Expected flat settings fields.")
    return edits


@contextmanager
def reference_file(edits, directory, *, persist):
    encoded = edits.pop("reference_audio", None)
    name = edits.pop("reference_audio_name", None)
    if encoded is None and name is None:
        yield
        return
    if not isinstance(encoded, str) or not isinstance(name, str):
        raise invalid("Provide reference audio and its filename together.")
    suffix = Path(name).suffix.lower()
    if suffix not in {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"}:
        raise invalid("Unsupported reference audio format.")
    try:
        audio = base64.b64decode(encoded, validate=True)
    except ValueError:
        raise invalid("Invalid reference audio encoding.") from None
    if not audio or len(audio) > MAX_AUDIO:
        raise invalid("Invalid reference audio size.")
    directory.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(dir=directory, suffix=suffix, delete=False)
    path = Path(file.name)
    try:
        with file:
            file.write(audio)
        edits["ref_audio_path"] = str(path.resolve())
        yield
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    finally:
        if not persist:
            path.unlink(missing_ok=True)


@router.get("")
async def get_settings(request: Request):
    state = request.app.state
    state.settings_editor.reload()
    return settings_snapshot(state)


async def apply(request, *, start):
    edits = await read_edits(request)
    state = request.app.state
    editor = state.settings_editor
    async with state.settings_lock:
        if start and state.human_chat_application is not None:
            if edits:
                raise ApiError(409, "already_running", "HumanChat is already running.")
            return settings_snapshot(state)
        editor.reload()
        with reference_file(edits, editor.env_path.parent / "data" / "reference_audio", persist=True):
            settings, character, raw, changes = editor.prepare(edits)
            if start and not settings.openai_api_key.strip():
                raise invalid("请先填写聊天 API Key。")
            try:
                editor.save(edits, raw, changes)
            except OSError:
                raise ApiError(500, "settings_save_failed", "Cannot write the local settings files.") from None
        if start:
            try:
                state.start(settings, character)
            except Exception:
                raise ApiError(503, "startup_failed", "Could not start HumanChat. Check the saved settings.") from None
            state.active_preferences = dict(avatar=character.avatar, auto_speak=character.auto_speak,
                                            reply_language=character.reply_language,
                                            text_lang=character.tts.text_lang if character.tts else "")
        return settings_snapshot(state)


@router.post("/start")
async def start(request: Request):
    return await apply(request, start=True)


@router.patch("")
async def save(request: Request):
    return await apply(request, start=False)


def probe(kind, settings, character):
    if kind == "chat":
        if not settings.openai_api_key.strip():
            raise invalid("请先填写聊天 API Key。")
        from openai import OpenAI

        with OpenAI(api_key=settings.openai_api_key, base_url=settings.llm_base_url,
                    http_client=httpx.Client(trust_env=should_trust_environment_proxy(settings.llm_base_url)),
                    max_retries=0, timeout=settings.llm_timeout_seconds) as client:
            reply = client.chat.completions.create(model=settings.llm_model,
                                                   messages=[{"role": "user", "content": "Hi"}], max_tokens=8)
            if not reply.choices or not reply.choices[0].message:
                raise ValueError("No chat completion received.")
    elif kind == "stt":
        service = create_stt_service(settings)
        if service is None:
            raise invalid("请先填写语音识别 API Key 和模型 ID。")
        with closing(service), io.BytesIO() as audio:
            with wave.open(audio, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(32000))
            try:
                service.transcribe(audio.getvalue(), filename="silence.wav", content_type="audio/wav")
            except EmptyTranscript:
                pass  # The endpoint processed silence successfully.
    else:
        service = create_tts_service(settings, character)
        if service is None:
            raise invalid("请先填写 TTS 服务地址，并补齐参考录音和参考原文。")
        with closing(service) as client:
            client.synthesize(character.tts.prompt_text, character.tts)


def probe_failure(kind: str, exc: Exception) -> str:
    # Voice adapters wrap transport errors to keep provider details out of user messages.
    cause = exc.__cause__ if isinstance(exc, (SpeechRecognitionError, SpeechSynthesisError)) and exc.__cause__ else exc
    status = None
    if isinstance(cause, APIStatusError):
        status = cause.status_code
    elif isinstance(cause, httpx.HTTPStatusError):
        status = cause.response.status_code
    logger.warning("Settings probe %s failed: %s (upstream status: %s)", kind, type(cause).__name__, status)
    label = PROBE_LABELS[kind]
    if isinstance(cause, (APITimeoutError, httpx.TimeoutException)):
        return f"{label}请求超时，请稍后再试。"
    if isinstance(cause, (APIConnectionError, httpx.RequestError)):
        return ("未能连接到 TTS 服务，请确认服务已启动、地址和端口正确后再测试。"
                if kind == "tts" else f"未能连接到{label}服务，请检查 API 地址和网络。")
    if status == 401:
        return f"{label}服务拒绝了身份验证（401），请检查凭据。"
    if status == 403:
        return f"{label}服务拒绝访问（403），请检查账号权限。"
    if status == 429:
        return f"{label}服务限制了请求（429），请检查额度或稍后再试。"
    if kind == "tts" and (status or isinstance(exc, SpeechSynthesisError)):
        detail = f"（HTTP {status}）" if status else ""
        return f"已连接到 TTS，但没有合成有效音频{detail}。请检查参考录音、原文、语言及服务日志。"
    if status in (400, 404, 422):
        return f"{label}服务不接受该请求（HTTP {status}），请检查 API 地址、模型 ID 及模型是否可用。"
    if status:
        return f"{label}服务返回 HTTP {status}，请检查服务状态。"
    return f"{label}测试未取得可用结果，请查看后端日志。"


@router.post("/test/{kind}")
async def test_connection(kind: Literal["chat", "stt", "tts"], request: Request):
    edits = await read_edits(request)
    editor = request.app.state.settings_editor
    editor.reload()
    with reference_file(edits, Path(tempfile.gettempdir()), persist=False):
        settings, character, _, _ = editor.prepare(edits, probe_kind=kind)
        try:
            await run_in_threadpool(probe, kind, settings, character)
        except ApiError:
            raise
        except Exception as exc:
            raise ApiError(502, "provider_test_failed", probe_failure(kind, exc)) from None
    return {"message": "TTS 测试合成成功。" if kind == "tts" else f"{PROBE_LABELS[kind]}连接成功。"}

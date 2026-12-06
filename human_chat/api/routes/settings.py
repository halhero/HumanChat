"""Local configuration form, startup confirmation and isolated provider probes."""

import base64
import io
import json
import os
import re
import tempfile
import wave
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal

import httpx
import yaml
from dotenv.parser import parse_stream
from fastapi import APIRouter, Depends, Request
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from human_chat.api.errors import ApiError
from human_chat.api.dependencies import require_local_request
from human_chat.character import Character
from human_chat.config import PROJECT_ROOT, Settings, _ENV_OVERRIDES, configured_fields
from human_chat.logging_config import get_logger
from human_chat.voice.http import should_trust_environment_proxy
from human_chat.voice.resources import create_stt_service
from human_chat.voice.stt import EmptyTranscript, SpeechRecognitionError, stt_endpoint
from human_chat.voice.tts import GptSoVitsTtsService, SpeechSynthesisError


CONNECTION = {"llm_model", "llm_base_url", "openai_api_key", "stt_model",
              "stt_base_url", "stt_provider", "stt_api_key", "tts_service_url"}
KEYS = {"openai_api_key", "stt_api_key"}
VOICE = {"ref_audio_path", "prompt_text", "prompt_lang", "text_lang"}
PROFILE = {"auto_speak", "avatar", "reply_language"}
MAX_AUDIO = 16 * 1024 * 1024
PROBE_FIELDS = {"chat": {"llm_model", "llm_base_url", "openai_api_key"},
                "stt": {"stt_model", "stt_base_url", "stt_provider", "stt_api_key"},
                "tts": {"tts_service_url"} | VOICE}
PROBE_LABELS = {"chat": "聊天模型", "stt": "语音识别", "tts": "TTS"}
logger = get_logger(__name__)


def invalid(message):
    return ApiError(422, "invalid_settings", message)


def origin(url):
    try:
        parsed = httpx.URL(url)
        return parsed.scheme, parsed.host, parsed.port
    except httpx.InvalidURL:
        return None


router = APIRouter(prefix="/settings", tags=["settings"], dependencies=[Depends(require_local_request)])


def replace_file(path, content):
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    staging = Path(temp.name)
    try:
        with temp:
            temp.write(content)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def updated_env(original, changes):
    pending = {name: changes[field] for field, name, _ in _ENV_OVERRIDES if field in changes}
    lines = []
    existing = set()
    for binding in parse_stream(io.StringIO(original)):
        existing.add(binding.key)
        line = binding.original.string
        if binding.key in pending:
            # Preserve comments and surrounding blank lines on edited assignments.
            match = re.search(r"""=(?:[ \t]*(?:'(?:\\.|[^'])*'|"(?:\\.|[^"])*")|[^\r\n]*?)"""
                              r"""([ \t]+#[^\r\n]*)?(\r?\n)?$""", line, re.S)
            if not match:
                raise invalid("Cannot update the existing environment assignment.")
            line = line[:match.start()] + "=" + quote_env(pending[binding.key]) + "".join(
                part or "" for part in match.groups())
        lines.append(line)
    result = "".join(lines)
    for name, value in pending.items():
        if name not in existing:
            if result and not result.endswith("\n"):
                result += "\n"
            result += f"{name}={quote_env(value)}\n"
    return result


def quote_env(value):
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


class SettingsForm:
    def __init__(self, env_path: Path, base: Settings | None):
        self.env_path = env_path
        self.base = base or Settings()
        self.read_environment = base is None
        self.reload()

    def reload(self):
        values, environment = configured_fields(self.env_path, process_environment=self.read_environment)
        self.explicit = self.base.model_fields_set | values.keys()
        self.values = self.base.model_dump() | values
        # The HTTP shell needs deployment settings, not a valid model configuration.
        self.boot_settings = Settings(**{k: v for k, v in self.values.items() if k not in CONNECTION})
        self.environment = CONNECTION & environment

    def character_data(self):
        return yaml.safe_load(self.boot_settings.character_path.read_text(encoding="utf-8"))

    def snapshot(self, state):
        raw = self.character_data()
        values = {k: self.values[k] if k in self.explicit or k in {"stt_model", "stt_provider"}
                  else "" for k in CONNECTION - KEYS}
        values.update({k: raw.get(k, False if k == "auto_speak" else "") for k in PROFILE})
        values.update({k: (raw.get("tts") or {}).get(k, "") for k in VOICE})
        return dict(running=state.human_chat_application is not None, values=values,
                    configured_keys={k: bool(self.values[k].strip()) for k in KEYS},
                    environment_fields=sorted(self.environment), active=state.active_preferences)

    def prepare(self, edits, *, probe_kind=None):
        if edits.keys() - (CONNECTION | VOICE | PROFILE):
            raise invalid("Unknown settings field.")
        values = self.values
        if probe_kind:
            fields = PROBE_FIELDS[probe_kind]
            edits = {k: v for k, v in edits.items() if k in fields}
            values = self.boot_settings.model_dump() | {k: self.values[k] for k in fields & CONNECTION}
        if edits.keys() & self.environment:
            raise invalid("This setting is controlled by the process environment.")
        for k, v in edits.items():
            if not isinstance(v, bool if k == "auto_speak" else str):
                raise invalid(f"Invalid value for {k}.")
            if k in CONNECTION and ("\n" in v or "\r" in v or "\0" in v or "${" in v):
                raise invalid(f"Invalid characters in {k}.")
        changes = {k: edits[k] for k in CONNECTION & edits.keys()}
        try:
            settings = Settings(**(values | changes))
            settings._dotenv_path = self.env_path
            if edits.get("avatar") not in {None, "", "nanami"} and edits["avatar"] not in {
                p.stem for p in (PROJECT_ROOT / "web/src/assets/avatars").glob("*")
                if p.suffix in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file()
            }:
                raise invalid("Select an installed avatar preset.")
            for k in ("llm_base_url", "stt_base_url", "tts_service_url"):
                value = getattr(settings, k)
                if value or k == "llm_base_url":
                    url = httpx.URL(value)
                    if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
                        raise invalid(f"Invalid {k}.")
            changed_chat = origin(values["llm_base_url"]) != origin(settings.llm_base_url)
            changed_stt = origin(stt_endpoint(values["stt_provider"], values["stt_base_url"])) != origin(
                stt_endpoint(settings.stt_provider, settings.stt_base_url))
            for key, changed in (("openai_api_key", changed_chat), ("stt_api_key", changed_stt)):
                if changed and (getattr(settings, key) or key in self.environment) and not edits.get(key, "").strip():
                    raise invalid(f"Supply {key} explicitly when changing its endpoint.")
            if (not probe_kind and changed_chat and
                    settings.memory_embedding_api_key and not settings.memory_embedding_base_url):
                raise invalid("Set an explicit memory embedding endpoint before changing the chat endpoint.")
            if probe_kind in {"chat", "stt"}:
                return settings, None, None, changes
            raw = self.character_data()
            raw.update({k: edits[k] for k in PROFILE & edits.keys()})
            if VOICE & edits.keys():
                raw["tts"] = {"ref_audio_path": "", "prompt_text": "", **(raw.get("tts") or {}),
                              **{k: edits[k] for k in VOICE & edits.keys()}}
            character = Character.model_validate(raw)
        except ValidationError as exc:
            field = ".".join(map(str, exc.errors(include_input=False)[0]["loc"]))
            raise invalid(f"Invalid setting: {field}.") from None
        except (ValueError, httpx.InvalidURL):
            raise invalid("Invalid provider or character settings.") from None
        return settings, character, raw, changes

    def save(self, edits, raw, changes):
        writes = {}
        if changes:
            path = self.env_path
            original = path.read_bytes() if path.exists() else b""
            writes[path] = updated_env(original.decode(), changes).encode()
        if edits.keys() & (VOICE | PROFILE):
            writes[self.boot_settings.character_path] = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False).encode()
        previous = {}
        try:
            for path, data in writes.items():
                old = path.read_bytes() if path.exists() else None
                replace_file(path, data)
                previous[path] = old
            self.reload()
        except Exception:
            for path, old in previous.items():
                if old is None:
                    path.unlink()
                else:
                    replace_file(path, old)
            raise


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
    state.settings_form.reload()
    return state.settings_form.snapshot(state)


async def apply(request, *, start):
    edits = await read_edits(request)
    state = request.app.state
    form = state.settings_form
    async with state.settings_lock:
        if start and state.human_chat_application is not None:
            if edits:
                raise ApiError(409, "already_running", "HumanChat is already running.")
            return form.snapshot(state)
        form.reload()
        with reference_file(edits, form.env_path.parent / "data" / "reference_audio", persist=True):
            settings, character, raw, changes = form.prepare(edits)
            if start and not settings.openai_api_key.strip():
                raise invalid("请先填写聊天 API Key。")
            try:
                form.save(edits, raw, changes)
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
        return form.snapshot(state)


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
        if not character.tts or not character.tts.configured or not settings.tts_service_url:
            raise invalid("请先填写 TTS 服务地址，并补齐参考录音和参考原文。")
        with closing(GptSoVitsTtsService(settings.tts_service_url, timeout_seconds=settings.tts_request_timeout_seconds)) as client:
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
    form = request.app.state.settings_form
    form.reload()
    with reference_file(edits, Path(tempfile.gettempdir()), persist=False):
        settings, character, _, _ = form.prepare(edits, probe_kind=kind)
        try:
            await run_in_threadpool(probe, kind, settings, character)
        except ApiError:
            raise
        except Exception as exc:
            raise ApiError(502, "provider_test_failed", probe_failure(kind, exc)) from None
    return {"message": "TTS 测试合成成功。" if kind == "tts" else f"{PROBE_LABELS[kind]}连接成功。"}

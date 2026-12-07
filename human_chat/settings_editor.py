"""Read, validate and persist edits to local HumanChat configuration files."""

import io
import os
import re
import tempfile
from pathlib import Path

import httpx
import yaml
from dotenv.parser import parse_stream
from pydantic import ValidationError

from human_chat.character import Character
from human_chat.config import PROJECT_ROOT, Settings, _ENV_OVERRIDES, configured_fields
from human_chat.voice.stt import stt_endpoint


CONNECTION = {"llm_model", "llm_base_url", "openai_api_key", "stt_model",
              "stt_base_url", "stt_provider", "stt_api_key", "tts_service_url"}
KEYS = {"openai_api_key", "stt_api_key"}
VOICE = {"ref_audio_path", "prompt_text", "prompt_lang", "text_lang"}
PROFILE = {"auto_speak", "avatar", "reply_language"}
PROBE_FIELDS = {"chat": {"llm_model", "llm_base_url", "openai_api_key"},
                "stt": {"stt_model", "stt_base_url", "stt_provider", "stt_api_key"},
                "tts": {"tts_service_url"} | VOICE}


class InvalidSettings(Exception):
    pass


def origin(url):
    try:
        parsed = httpx.URL(url)
        return parsed.scheme, parsed.host, parsed.port
    except httpx.InvalidURL:
        return None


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
                raise InvalidSettings("Cannot update the existing environment assignment.")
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


class SettingsEditor:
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

    def public_configuration(self):
        raw = self.character_data()
        values = {k: self.values[k] if k in self.explicit or k in {"stt_model", "stt_provider"}
                  else "" for k in CONNECTION - KEYS}
        values.update({k: raw.get(k, False if k == "auto_speak" else "") for k in PROFILE})
        values.update({k: (raw.get("tts") or {}).get(k, "") for k in VOICE})
        return dict(values=values,
                    configured_keys={k: bool(self.values[k].strip()) for k in KEYS},
                    environment_fields=sorted(self.environment))

    def prepare(self, edits, *, probe_kind=None):
        if edits.keys() - (CONNECTION | VOICE | PROFILE):
            raise InvalidSettings("Unknown settings field.")
        values = self.values
        if probe_kind:
            fields = PROBE_FIELDS[probe_kind]
            edits = {k: v for k, v in edits.items() if k in fields}
            values = self.boot_settings.model_dump() | {k: self.values[k] for k in fields & CONNECTION}
        if edits.keys() & self.environment:
            raise InvalidSettings("This setting is controlled by the process environment.")
        for k, v in edits.items():
            if not isinstance(v, bool if k == "auto_speak" else str):
                raise InvalidSettings(f"Invalid value for {k}.")
            if k in CONNECTION and ("\n" in v or "\r" in v or "\0" in v or "${" in v):
                raise InvalidSettings(f"Invalid characters in {k}.")
        changes = {k: edits[k] for k in CONNECTION & edits.keys()}
        try:
            settings = Settings(**(values | changes))
            settings._dotenv_path = self.env_path
            if edits.get("avatar") not in {None, "", "nanami"} and edits["avatar"] not in {
                p.stem for p in (PROJECT_ROOT / "web/src/assets/avatars").glob("*")
                if p.suffix in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file()
            }:
                raise InvalidSettings("Select an installed avatar preset.")
            for k in ("llm_base_url", "stt_base_url", "tts_service_url"):
                value = getattr(settings, k)
                if value or k == "llm_base_url":
                    url = httpx.URL(value)
                    if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
                        raise InvalidSettings(f"Invalid {k}.")
            changed_chat = origin(values["llm_base_url"]) != origin(settings.llm_base_url)
            changed_stt = origin(stt_endpoint(values["stt_provider"], values["stt_base_url"])) != origin(
                stt_endpoint(settings.stt_provider, settings.stt_base_url))
            for key, changed in (("openai_api_key", changed_chat), ("stt_api_key", changed_stt)):
                if changed and (getattr(settings, key) or key in self.environment) and not edits.get(key, "").strip():
                    raise InvalidSettings(f"Supply {key} explicitly when changing its endpoint.")
            if (not probe_kind and changed_chat and
                    settings.memory_embedding_api_key and not settings.memory_embedding_base_url):
                raise InvalidSettings("Set an explicit memory embedding endpoint before changing the chat endpoint.")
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
            raise InvalidSettings(f"Invalid setting: {field}.") from None
        except (ValueError, httpx.InvalidURL):
            raise InvalidSettings("Invalid provider or character settings.") from None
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

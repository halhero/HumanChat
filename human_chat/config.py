import os
from pathlib import Path
from typing import Literal

from dotenv.main import DotEnv
from pydantic import BaseModel, Field, PrivateAttr, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_UNSET = object()


def file_environment(path: Path):
    # Match load_dotenv(override=False) interpolation without changing os.environ.
    return DotEnv(path, encoding="utf-8", override=False).dict()


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_path(value: str):
    if not value.strip():
        return _UNSET
    path = Path(value).expanduser()
    if not path.is_absolute():
        return PROJECT_ROOT / path
    return path


def _parse_optional_path(value: str) -> Path | None:
    if not value.strip():
        return None
    parsed = _parse_path(value)
    return None if parsed is _UNSET else parsed


class Settings(BaseModel):
    _dotenv_path: Path | None = PrivateAttr(default=None)

    def mcp_environment(self):
        file_values = file_environment(self._dotenv_path) if self._dotenv_path else {}
        return {**file_values, **os.environ}

    openai_api_key: str = Field(default="", description="API key for the chat model provider.")
    llm_model: str = "qwen3.5-flash"
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_timeout_seconds: float = Field(default=60, ge=1, le=600)
    chat_context_tokens: int = Field(default=32000, ge=4000, le=1000000)
    chat_output_tokens: int = Field(default=2048, ge=256, le=32000)
    react_tool_call_limit: int = Field(default=3, ge=1, le=20)
    plan_initial_max_steps: int = Field(default=6, ge=1, le=20)
    plan_hard_execution_limit: int = Field(default=12, ge=1, le=50)
    plan_step_tool_call_limit: int = Field(default=4, ge=1, le=20)
    stt_provider: Literal["dashscope", "openai"] = "dashscope"
    stt_api_key: str = ""
    stt_model: str = "qwen3-asr-flash"
    stt_base_url: str = ""
    stt_timeout_seconds: float = Field(default=60, ge=1, le=600)
    stt_max_audio_bytes: int = Field(
        default=25 * 1024 * 1024,
        ge=1024,
        le=100 * 1024 * 1024,
    )
    memory_extraction_enabled: bool = True
    memory_processing_tokens: int = Field(default=16000, ge=2000, le=100000)
    memory_candidate_limit: int = Field(default=8, ge=1, le=30)
    memory_recall_limit: int = Field(default=24, ge=4, le=100)
    memory_history_tokens: int = Field(default=3000, ge=0, le=16000)
    memory_output_tokens: int = Field(default=4096, ge=512, le=16000)
    memory_embedding_model: str = "text-embedding-v4"
    memory_embedding_base_url: str = ""
    memory_embedding_api_key: str = ""
    memory_semantic_enabled: bool = True
    memory_user_id: str = "default"
    memory_backend: str = "sqlite"
    memory_postgres_uri: str = ""
    checkpoint_backend: str = "sqlite"
    checkpoint_allow_memory_fallback: bool = False
    mcp_enabled: bool = False
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ]
    )
    frontend_dist_path: Path = PROJECT_ROOT / "web" / "dist"

    character_path: Path = PROJECT_ROOT / "characters" / "nanami.yaml"
    memory_path: Path = PROJECT_ROOT / "data" / "memory" / "user_profile.sqlite"
    checkpoint_path: Path = PROJECT_ROOT / "data" / "checkpoints" / "langgraph.sqlite"
    mcp_config_path: Path = PROJECT_ROOT / "config" / "mcp_servers.json"
    session_dir: Path = PROJECT_ROOT / "data" / "sessions"

    tts_service_url: str = "http://127.0.0.1:9880"
    tts_auto_start: bool = False
    tts_request_timeout_seconds: float = Field(default=60, ge=1, le=600)
    tts_startup_timeout_seconds: float = Field(default=30, ge=1, le=300)
    gpt_sovits_dir: Path | None = None
    gpt_sovits_python: Path | None = None
    gpt_sovits_api_script: str = "api_v2.py"

    @property
    def effective_embedding_base_url(self) -> str:
        return self.memory_embedding_base_url or self.llm_base_url

    @property
    def stt_upload_limit_bytes(self) -> int:
        # Leave headroom for base64 and the data URL within Qwen's 10 MiB limit.
        if self.stt_provider == "dashscope":
            return min(self.stt_max_audio_bytes, 7 * 1024 * 1024)
        return self.stt_max_audio_bytes

    @model_validator(mode="after")
    def validate_chat_window(self):
        if self.chat_output_tokens >= self.chat_context_tokens:
            raise ValueError("Chat output reserve must be smaller than the total context window")
        if self.plan_initial_max_steps > self.plan_hard_execution_limit:
            raise ValueError("Initial plan size must not exceed the hard execution limit")
        return self


_ENV_OVERRIDES = (
    ("openai_api_key", "OPENAI_API_KEY", str),
    ("llm_model", "HUMANCHAT_LLM_MODEL", str),
    ("llm_base_url", "HUMANCHAT_LLM_BASE_URL", str),
    ("llm_timeout_seconds", "HUMANCHAT_LLM_TIMEOUT_SECONDS", float),
    ("chat_context_tokens", "HUMANCHAT_CHAT_CONTEXT_TOKENS", int),
    ("chat_output_tokens", "HUMANCHAT_CHAT_OUTPUT_TOKENS", int),
    ("react_tool_call_limit", "HUMANCHAT_REACT_TOOL_CALL_LIMIT", int),
    ("plan_initial_max_steps", "HUMANCHAT_PLAN_INITIAL_MAX_STEPS", int),
    ("plan_hard_execution_limit", "HUMANCHAT_PLAN_HARD_EXECUTION_LIMIT", int),
    ("plan_step_tool_call_limit", "HUMANCHAT_PLAN_STEP_TOOL_CALL_LIMIT", int),
    ("stt_provider", "HUMANCHAT_STT_PROVIDER", str),
    ("stt_api_key", "HUMANCHAT_STT_API_KEY", str),
    ("stt_model", "HUMANCHAT_STT_MODEL", str),
    ("stt_base_url", "HUMANCHAT_STT_BASE_URL", str),
    ("stt_timeout_seconds", "HUMANCHAT_STT_TIMEOUT_SECONDS", float),
    ("stt_max_audio_bytes", "HUMANCHAT_STT_MAX_AUDIO_BYTES", int),
    (
        "memory_extraction_enabled",
        "HUMANCHAT_MEMORY_EXTRACTION_ENABLED",
        _parse_bool,
    ),
    ("memory_user_id", "HUMANCHAT_MEMORY_USER_ID", str),
    ("memory_processing_tokens", "HUMANCHAT_MEMORY_PROCESSING_TOKENS", int),
    ("memory_candidate_limit", "HUMANCHAT_MEMORY_CANDIDATE_LIMIT", int),
    ("memory_recall_limit", "HUMANCHAT_MEMORY_RECALL_LIMIT", int),
    ("memory_history_tokens", "HUMANCHAT_MEMORY_HISTORY_TOKENS", int),
    ("memory_output_tokens", "HUMANCHAT_MEMORY_OUTPUT_TOKENS", int),
    ("memory_embedding_model", "HUMANCHAT_MEMORY_EMBEDDING_MODEL", str),
    ("memory_embedding_base_url", "HUMANCHAT_MEMORY_EMBEDDING_BASE_URL", str),
    ("memory_embedding_api_key", "HUMANCHAT_MEMORY_EMBEDDING_API_KEY", str),
    ("memory_semantic_enabled", "HUMANCHAT_MEMORY_SEMANTIC_ENABLED", _parse_bool),
    ("memory_backend", "HUMANCHAT_MEMORY_BACKEND", str),
    ("memory_postgres_uri", "HUMANCHAT_MEMORY_POSTGRES_URI", str),
    ("checkpoint_backend", "HUMANCHAT_CHECKPOINT_BACKEND", str),
    (
        "checkpoint_allow_memory_fallback",
        "HUMANCHAT_CHECKPOINT_ALLOW_MEMORY_FALLBACK",
        _parse_bool,
    ),
    ("mcp_enabled", "HUMANCHAT_MCP_ENABLED", _parse_bool),
    ("api_host", "HUMANCHAT_API_HOST", str),
    ("api_port", "HUMANCHAT_API_PORT", int),
    (
        "api_cors_origins",
        "HUMANCHAT_API_CORS_ORIGINS",
        lambda value: [
            origin.strip()
            for origin in value.split(",")
            if origin.strip()
        ],
    ),
    ("frontend_dist_path", "HUMANCHAT_FRONTEND_DIST_PATH", _parse_path),
    ("character_path", "HUMANCHAT_CHARACTER_PATH", _parse_path),
    ("memory_path", "HUMANCHAT_MEMORY_PATH", _parse_path),
    ("checkpoint_path", "HUMANCHAT_CHECKPOINT_PATH", _parse_path),
    ("mcp_config_path", "HUMANCHAT_MCP_CONFIG_PATH", _parse_path),
    ("session_dir", "HUMANCHAT_SESSION_DIR", _parse_path),
    ("tts_service_url", "HUMANCHAT_TTS_SERVICE_URL", str),
    ("tts_auto_start", "HUMANCHAT_TTS_AUTO_START", _parse_bool),
    (
        "tts_request_timeout_seconds",
        "HUMANCHAT_TTS_REQUEST_TIMEOUT_SECONDS",
        float,
    ),
    (
        "tts_startup_timeout_seconds",
        "HUMANCHAT_TTS_STARTUP_TIMEOUT_SECONDS",
        float,
    ),
    ("gpt_sovits_dir", "GPT_SOVITS_DIR", _parse_optional_path),
    ("gpt_sovits_python", "GPT_SOVITS_PYTHON", _parse_optional_path),
    ("gpt_sovits_api_script", "GPT_SOVITS_API_SCRIPT", str),
)


def configured_fields(env_path: Path, *, process_environment=True):
    file_values = file_environment(env_path)
    values = {}
    environment_fields = set()
    for field_name, env_name, parser in _ENV_OVERRIDES:
        raw_value = file_values.get(env_name)
        if process_environment and env_name in os.environ:
            environment_fields.add(field_name)
            raw_value = os.environ[env_name]
        if raw_value is None:
            continue
        parsed_value = parser(raw_value)
        if parsed_value is not _UNSET:
            values[field_name] = parsed_value
    return values, environment_fields


def load_settings() -> Settings:
    path = PROJECT_ROOT / ".env"
    values, _ = configured_fields(path)
    settings = Settings(**values)
    settings._dotenv_path = path
    return settings

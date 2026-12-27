import json
import re
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from human_chat.logging_config import get_logger
from human_chat.session_models import SessionRecord

logger = get_logger(__name__)


class SessionRepository(Protocol):
    def load(self, session_id: str) -> SessionRecord:
        ...

    def save(self, session: SessionRecord) -> None:
        ...

    def list_recent(self, limit: int = 10) -> list[SessionRecord]:
        ...


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class JsonSessionRepository:
    def __init__(self, directory: Path):
        self.directory = directory

    def load(self, session_id: str) -> SessionRecord:
        path = self._session_path(session_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("id", path.stem)
        return SessionRecord.from_dict(data)

    def save(self, session: SessionRecord) -> None:
        path = self._session_path(session.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary_path.write_text(
                json.dumps(session.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except OSError:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Cannot clean up temporary session record %s", temporary_path)
            raise

    def list_recent(self, limit: int = 10) -> list[SessionRecord]:
        if limit <= 0 or not self.directory.exists():
            return []

        sessions = []
        for path in self.directory.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                data.setdefault("id", path.stem)
                sessions.append(SessionRecord.from_dict(data))
            except (OSError, ValueError, json.JSONDecodeError):
                continue

        sessions.sort(key=lambda item: item.updated_at, reverse=True)
        return sessions[:limit]

    def _session_path(self, session_id: str) -> Path:
        normalized = session_id.strip()
        if not normalized or not SESSION_ID_PATTERN.fullmatch(normalized):
            raise ValueError("会话 ID 格式无效。")
        return self.directory / f"{normalized}.json"

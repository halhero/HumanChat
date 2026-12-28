"""Process-scoped HumanChat application and managed resource composition."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import RunControl
from langgraph.types import Command

from human_chat.agent.graph import build_graph
from human_chat.character import Character, load_character
from human_chat.checkpointing import CheckpointerResource, open_checkpointer
from human_chat.config import Settings
from human_chat.llm import create_chat_model, create_embeddings
from human_chat.logging_config import get_logger
from human_chat.memory.context import MemoryContextBuilder
from human_chat.memory.resources import MemoryResource, open_memory_resource
from human_chat.memory.worker import MemoryWorker, open_memory_worker
from human_chat.messages import SourceMessage, message_text, new_source
from human_chat.session_models import SessionRecord, now_local
from human_chat.session_repository import JsonSessionRepository, SessionRepository
from human_chat.session_workspace import create_workspace, discard_empty_workspace, require_workspace
from human_chat.tool_registry import ToolRegistry
from human_chat.tool_resources import open_tool_registry
from human_chat.tool_search import ToolSearch
from human_chat.voice import (
    SpeechRecognitionError,
    SpeechSynthesisError,
    SynthesizedAudio,
    VoiceResource,
    open_voice_resource,
)

logger = get_logger(__name__)


class SessionCreationError(Exception):
    """The new session could not be persisted."""


@dataclass(frozen=True)
class ApplicationStatus:
    """Safe operational data that interface adapters may expose."""

    checkpoint_backend: str
    checkpoint_persistent: bool
    memory_backend: str
    memory_persistent: bool
    mcp_enabled: bool
    registered_tool_count: int
    stt_enabled: bool
    tts_enabled: bool


@dataclass(frozen=True)
class VoiceCapabilities:
    """Public voice capability state without exposing provider clients."""

    stt_enabled: bool
    tts_enabled: bool
    tts_available: bool
    tts_auto_start: bool


@dataclass(frozen=True)
class ChatMessage:
    """Framework-neutral message returned to interface adapters."""

    id: str
    role: Literal["user", "assistant"]
    content: str


def _graph_config(thread_id: str, checkpoint_id: str | None = None) -> dict:
    keys = {"thread_id": thread_id}
    if checkpoint_id is not None:
        keys["checkpoint_id"] = checkpoint_id
    return {"configurable": keys}


class HumanChatApplication:
    """Own backend resources and expose interface-neutral conversation use cases.

    Repository and framework resource objects deliberately remain private. FastAPI and
    future adapters call application methods instead of coordinating storage or LangGraph
    directly.
    """

    def __init__(
        self,
        settings: Settings,
        graph,
        session_repository: SessionRepository,
        checkpoint: CheckpointerResource,
        memory: MemoryResource,
        memory_worker: MemoryWorker | None,
        tool_registry: ToolRegistry,
        voice: VoiceResource,
    ) -> None:
        self._settings = settings
        self._graph = graph
        self._sessions = session_repository
        self._checkpoint = checkpoint
        self._memory = memory
        self._tool_registry = tool_registry
        self._voice = voice
        self._memory_worker = memory_worker
        # A checkpoint proves an interrupt exists, not that this instance offered the approval.
        self._live_review_ids: dict[str, str] = {}

    def status(self) -> ApplicationStatus:
        return ApplicationStatus(
            checkpoint_backend=self._checkpoint.backend,
            checkpoint_persistent=self._checkpoint.persistent,
            memory_backend=self._memory.backend,
            memory_persistent=self._memory.persistent,
            mcp_enabled=self._settings.mcp_enabled,
            registered_tool_count=len(self._tool_registry.registrations()),
            stt_enabled=self._voice.stt is not None,
            tts_enabled=self._voice.tts is not None,
        )

    def voice_capabilities(self) -> VoiceCapabilities:
        tts = self._voice.tts
        return VoiceCapabilities(
            stt_enabled=self._voice.stt is not None,
            tts_enabled=tts is not None,
            tts_available=tts.is_available() if tts is not None else False,
            tts_auto_start=self._settings.tts_auto_start,
        )

    def transcribe_audio(
        self,
        audio: bytes,
        *,
        filename: str,
        content_type: str,
    ) -> str:
        service = self._voice.stt
        if service is None:
            raise SpeechRecognitionError("语音识别服务未配置。")
        return service.transcribe(
            audio,
            filename=filename,
            content_type=content_type,
        )

    def synthesize_speech(self, text: str) -> SynthesizedAudio:
        service = self._voice.tts
        voice_config = self._voice.character.tts
        if service is None or voice_config is None:
            raise SpeechSynthesisError("当前角色未配置 TTS 服务。")
        return service.synthesize(text, voice_config)

    def create_session(self) -> SessionRecord:
        session = SessionRecord.create()
        session.checkpoint_backend = self._checkpoint.backend
        workspace = create_workspace(session.id)
        try:
            self._sessions.save(session)
        except OSError as exc:
            logger.exception("Cannot save new session %s", session.id)
            discard_empty_workspace(workspace)
            raise SessionCreationError(
                f"无法在 {self._settings.session_dir} 保存会话记录：{exc.strerror}。"
                "请检查写入权限和磁盘空间后再次点击“新建对话”。"
            ) from exc
        return session

    def get_session(self, session_id: str) -> SessionRecord:
        return self._sessions.load(session_id)

    def list_sessions(self, limit: int = 20) -> list[SessionRecord]:
        return self._sessions.list_recent(limit=limit)

    def get_session_with_messages(
        self,
        session_id: str,
    ) -> tuple[SessionRecord, list[ChatMessage]]:
        session = self.get_session(session_id)
        snapshot = self._read_session_snapshot(session)
        messages = snapshot.values.get("messages", []) if snapshot.values else []
        public_messages = []
        for index, message in enumerate(messages):
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue
            content = message_text(message)
            if content:
                public_messages.append(
                    ChatMessage(
                        id=getattr(message, "id", None)
                        or f"{session.id}-{index}",
                        role=role,
                        content=content,
                    )
                )
        return session, public_messages

    def _read_session_snapshot(self, session: SessionRecord):
        snapshot = self._graph.get_state(_graph_config(session.thread_id))
        if session.message_count and not snapshot.values.get("messages"):
            logger.warning("Session %s has metadata but no checkpoint history.", session.id)
        return snapshot

    def recover_session_review(self, session: SessionRecord) -> dict | None:
        """Recover true interrupts, but never replay an abandoned executor invocation."""
        snapshot = self._read_session_snapshot(session)
        for pending in snapshot.interrupts:
            if isinstance(pending.value, dict):
                actions = pending.value.get("action_requests", [])
                if (any(action["name"] != "ask_user" for action in actions)
                        and self._live_review_ids.get(session.id) != pending.id):
                    self.discard_pending_turn(session.id)
                    return None
                return {**pending.value, "interrupt_id": pending.id}
        if not snapshot.interrupts and snapshot.next in (("run_react_agent",), ("execute_plan_step",)):
            source = snapshot.values.get("input_source")
            recent = snapshot.values.get("messages", [])[-2:]
            if (source and source["session_id"] == session.id and source["user_id"] == self._settings.memory_user_id
                    and not any(message.id == source["id"] for message in recent)):
                self.discard_pending_turn(session.id)
        return None

    def tool_availability(self, name: str, source: str) -> str:
        return self._tool_registry.availability(name, source)

    def discard_pending_turn(self, session_id: str) -> None:
        """Finish a stopped conversation phase without running pending tools.

        The caller must have stopped the worker first. Updating as the terminal node
        clears pending Graph tasks while retaining the committed message history.
        """
        session = self.get_session(session_id)
        self._live_review_ids.pop(session_id, None)
        config = _graph_config(session.thread_id)
        snapshot = self._graph.get_state(config)
        if self._memory_worker is not None:
            self._memory_worker.discard_input(snapshot)
        if snapshot.next:
            self._graph.update_state(
                config,
                {
                    "question": "",
                    "input_source": None,
                    "resolved_request": "",
                    "clarification_question": "",
                    "assistant_text": "",
                    "memory_context": {},
                    "remaining_steps": [],
                    "step_history": [],
                    "step_used_ask_user": False,
                    "plan_end_reason": None,
                },
                as_node="finish_turn",
            )

    def stream_turn(
        self,
        session_id: str,
        question: str,
        *,
        control: RunControl,
    ) -> Iterator[tuple[str, Any]]:
        session = self.get_session(session_id)
        source = new_source(
            question,
            user_id=self._settings.memory_user_id,
            session_id=session.id,
        )
        yield from self._stream_graph(session, source, control=control)

    def resume_turn(
        self,
        session_id: str,
        value: dict,
        *,
        control: RunControl,
    ) -> Iterator[tuple[str, Any]]:
        session = self.get_session(session_id)
        if self.recover_session_review(session) is None:
            raise ValueError("当前会话没有可恢复的确认请求。")
        self._live_review_ids.pop(session_id, None)
        yield from self._stream_graph(
            session,
            Command(resume={"decisions": value["decisions"]}),
            control=control,
        )

    def _stream_graph(
        self,
        session: SessionRecord,
        request: SourceMessage | Command,
        *,
        control: RunControl,
    ) -> Iterator[tuple[str, Any]]:
        # Before registration and failure cleanup: a rejected input has no checkpoint.
        context: dict[str, Any] = {"work_dir": require_workspace(session.id)}
        if self._settings._dotenv_path is not None:
            context["dotenv_path"] = self._settings._dotenv_path.resolve()
        question = None
        if isinstance(request, SourceMessage):
            question = request.content
            graph_input = {"question": question, "input_source": request.model_dump(mode="json")}
            if self._memory_worker is not None:
                self._memory_worker.register_input(session.thread_id, request)
        else:
            graph_input = request
        latest_state: dict = {}
        try:
            for mode, data in self._graph.stream(
                graph_input,
                config=_graph_config(session.thread_id),
                context=context,
                stream_mode=["updates", "values", "custom"],
                durability="sync",
                control=control,
            ):
                if mode == "values" and isinstance(data, dict):
                    latest_state = data
                if mode == "updates" and data.get("__interrupt__"):
                    self._live_review_ids[session.id] = data["__interrupt__"][0].id
                yield mode, data
            if self._memory_worker is not None:
                snapshot = self._graph.get_state(_graph_config(session.thread_id))
                self._memory_worker.enqueue_completed(session.id, snapshot)
        except Exception:
            if self._memory_worker is not None:
                snapshot = self._graph.get_state(_graph_config(session.thread_id))
                self._memory_worker.discard_input(snapshot)
            raise
        finally:
            if latest_state:
                self._save_session_state(
                    session,
                    latest_state,
                    question=question,
                )

    def _save_session_state(
        self,
        session: SessionRecord,
        result: dict,
        *,
        question: str | None = None,
    ) -> None:
        messages = result.get("messages", [])
        title = session.title
        if question and title == "新对话":
            title = _session_title(question)
        updated = session.model_copy(
            update={
                "title": title,
                "message_count": len(messages),
                "updated_at": now_local(),
                "checkpoint_backend": self._checkpoint.backend,
                "recoverable": self._checkpoint.persistent,
            }
        )
        self._sessions.save(updated)


@contextmanager
def open_human_chat_application(
    settings: Settings,
    *,
    character: Character | None = None,
    session_repository: SessionRepository | None = None,
) -> Iterator[HumanChatApplication]:
    """Open every process-scoped resource in dependency order."""

    repository = session_repository or JsonSessionRepository(settings.session_dir)
    if character is None:
        character = load_character(settings.character_path)
    embeddings = create_embeddings(settings)
    with (
        open_checkpointer(settings) as checkpoint,
        open_memory_resource(settings, embeddings=embeddings if settings.memory_semantic_enabled else None) as memory,
        open_tool_registry(settings) as tool_registry,
        open_voice_resource(settings, character) as voice,
    ):
        memory_llm = create_chat_model(settings, for_memory=True)
        graph = build_graph(
            settings,
            checkpointer=checkpoint.saver,
            memory_service=memory.service,
            memory_retriever=memory.retriever,
            tool_search=ToolSearch(tool_registry, embeddings),
            tool_registry=tool_registry,
            character=character,
            context_builder=MemoryContextBuilder(memory.retriever, memory_llm, settings),
        )

        def read_snapshot(thread_id: str, checkpoint_id: str | None = None):
            return graph.get_state(_graph_config(thread_id, checkpoint_id))

        with open_memory_worker(
            settings, memory, memory_llm,
            persistent_checkpoint=checkpoint.persistent,
            read_snapshot=read_snapshot,
        ) as worker:
            yield HumanChatApplication(
                settings=settings,
                graph=graph,
                session_repository=repository,
                checkpoint=checkpoint,
                memory=memory,
                memory_worker=worker,
                tool_registry=tool_registry,
                voice=voice,
            )


def _session_title(question: str, max_length: int = 48) -> str:
    normalized = " ".join(question.split())
    if len(normalized) <= max_length:
        return normalized
    return f"{normalized[:max_length].rstrip()}..."

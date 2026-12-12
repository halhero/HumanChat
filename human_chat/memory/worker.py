"""Turn confirmed checkpoint inputs into bounded, recoverable memory work."""

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from threading import Event, Thread

from langchain_core.messages import AIMessage, HumanMessage

from human_chat.config import Settings
from human_chat.context.history import select_recent_turns
from human_chat.logging_config import get_logger
from human_chat.memory.formation import FormationPlan, MemoryFormation
from human_chat.memory.jobs import MemoryJobs
from human_chat.memory.resources import MemoryResource, memory_sidecar_path
from human_chat.memory.service import MemoryService
from human_chat.messages import SourceBatch, SourceMessage, history_sources

logger = get_logger(__name__)


class MemoryWorker:
    def __init__(
        self, jobs: MemoryJobs, formation: MemoryFormation, service: MemoryService,
        read_snapshot: Callable, history_tokens: int,
    ):
        self.jobs = jobs
        self.formation = formation
        self.service = service
        self._read_snapshot = read_snapshot
        self._history_tokens = history_tokens
        self._wake, self._stop = Event(), Event()
        self._thread = None

    @staticmethod
    def _source_completed(snapshot, source_id):
        messages = snapshot.values.get("messages", []) if snapshot.values else []
        return (
            len(messages) >= 2
            and isinstance(messages[-2], HumanMessage)
            and messages[-2].id == source_id
            and isinstance(messages[-1], AIMessage)
        )

    def recover_pending(self):
        for pending in self.jobs.pending_sources():
            if pending["user_id"] != self.service.user_id:
                raise ValueError("Pending memory source belongs to another user")
            snapshot = self._read_snapshot(pending["thread_id"])
            source_data = snapshot.values.get("input_source") if snapshot.values else None
            if not source_data or source_data.get("id") != pending["source_id"]:
                self.jobs.clear_pending(pending["source_id"])
                continue
            if self._source_completed(snapshot, pending["source_id"]):
                checkpoint_id = snapshot.config["configurable"].get("checkpoint_id")
                if checkpoint_id is not None:
                    self.jobs.promote_pending(pending["source_id"], checkpoint_id)
                continue
            if not snapshot.interrupts:
                self.jobs.clear_pending(pending["source_id"])

    def register_input(self, thread_id: str, source: SourceMessage):
        self.jobs.register_pending(
            user_id=source.user_id,
            thread_id=thread_id,
            source_id=source.id,
            source_time=source.occurred_at,
        )

    def discard_input(self, snapshot):
        source = snapshot.values.get("input_source") if snapshot.values else None
        if source:
            self.jobs.clear_pending(source["id"])

    def enqueue_completed(self, session_id: str, snapshot):
        if not snapshot.values:
            return
        source_data = snapshot.values.get("input_source")
        checkpoint_id = snapshot.config["configurable"].get("checkpoint_id")
        if not source_data or checkpoint_id is None:
            return
        source = SourceMessage.model_validate(source_data)
        if source.user_id != self.service.user_id or source.session_id != session_id:
            raise ValueError("Memory source identity does not match its session")
        if source.occurred_at is None or not self._source_completed(snapshot, source.id):
            return
        self.jobs.promote_pending(source.id, checkpoint_id)
        self._wake.set()

    def _load_source(self, job):
        snapshot = self._read_snapshot(job["thread_id"], job["checkpoint_id"])
        messages = snapshot.values.get("messages", [])
        source = SourceMessage.model_validate(snapshot.values.get("input_source"))
        if source.id != job["source_id"] or source.user_id != job["user_id"]:
            raise ValueError("Memory job source does not match its checkpoint")
        previous = select_recent_turns(
            messages, self._history_tokens, before_id=source.id,
        )
        context = history_sources(
            previous,
            user_id=job["user_id"],
            session_id=source.session_id,
        )
        return SourceBatch(
            user_id=job["user_id"],
            new_messages=[source],
            context_messages=context,
        )

    def start(self):
        self._thread = Thread(target=self._run, name="human-chat-memory", daemon=False)
        self._thread.start()

    def process_one(self):
        job = self.jobs.get_next_due_job()
        if job is None:
            return False
        try:
            if job["user_id"] != self.service.user_id:
                raise ValueError("Maintenance job belongs to another user")
            if job["plan"]:
                plan = FormationPlan.model_validate_json(job["plan"])
            else:
                plan = self.formation.prepare(self._load_source(job), job["id"])
                self.jobs.save_plan(job["id"], plan)
            outcomes = [self.service.apply(operation).outcome for operation in plan.operations]
            self.jobs.finish(job["id"], ",".join(outcomes) if outcomes else "no_supported_change")
            if plan.diagnostics:
                logger.info("Memory job %s deferred/rejected %s candidates", job["id"], len(plan.diagnostics))
        except Exception:
            logger.exception("Memory job %s failed", job["id"])
            self.jobs.failed(job)
        return True

    def _run(self):
        while not self._stop.is_set():
            processed = self.process_one()
            if not processed:
                self._wake.wait(5)
                self._wake.clear()

    def close(self):
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join()


@contextmanager
def open_memory_worker(
    settings: Settings, memory: MemoryResource, llm, *,
    persistent_checkpoint: bool, read_snapshot: Callable,
) -> Iterator[MemoryWorker | None]:
    if not settings.memory_extraction_enabled:
        yield None
        return

    path = memory_sidecar_path(settings.memory_path, "jobs") if persistent_checkpoint else None
    formation = MemoryFormation(memory.service, llm, settings, memory.retriever)
    with closing(MemoryJobs(path)) as jobs:
        worker = MemoryWorker(jobs, formation, memory.service, read_snapshot, settings.memory_history_tokens)
        worker.recover_pending()
        worker.start()
        try:
            yield worker
        finally:
            worker.close()

import time
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage

import human_chat.memory.worker as worker_module
from human_chat.memory.formation import FormationPlan
from human_chat.memory.jobs import MemoryJobs
from human_chat.memory.worker import MemoryWorker
from human_chat.messages import new_source


def test_pending_source_is_durable_and_promoted_atomically(tmp_path):
    path = tmp_path / "jobs.sqlite"
    jobs = MemoryJobs(path)
    jobs.register_pending(
        user_id="default",
        thread_id="thread-1",
        source_id="source-1",
        source_time="2026-01-01",
    )
    jobs.close()

    jobs = MemoryJobs(path)
    assert [source["source_id"] for source in jobs.pending_sources()] == ["source-1"]

    job_id = jobs.promote_pending("source-1", "checkpoint-1")

    assert jobs.pending_sources() == []
    assert jobs.get_next_due_job()["id"] == job_id
    assert jobs.promote_pending("source-1", "checkpoint-2") is None
    assert jobs.get_next_due_job()["checkpoint_id"] == "checkpoint-1"
    jobs.close()


def test_retry_keeps_plan_saved_after_job_was_read(tmp_path, monkeypatch):
    path = tmp_path / "jobs.sqlite"
    jobs = MemoryJobs(path)
    jobs.register_pending(user_id="user", thread_id="thread", source_id="source", source_time="2026-01-01")
    job_id = jobs.promote_pending("source", "checkpoint")
    job = jobs.get_next_due_job()
    assert job["plan"] is None
    plan = FormationPlan()
    jobs.save_plan(job_id, plan)
    jobs.failed(job)
    jobs.close()

    later = time.time() + 10
    monkeypatch.setattr(time, "time", lambda: later)
    reopened = MemoryJobs(path)
    try:
        due = reopened.get_next_due_job()
        assert (due["id"], due["status"], due["attempts"]) == (job_id, "planned", 1)
        assert FormationPlan.model_validate_json(due["plan"]) == plan
    finally:
        reopened.close()


def test_completed_turn_enqueues_known_source_without_converting_history(monkeypatch):
    source = new_source("current", user_id="default", session_id="session")
    assistant = new_source("reply", user_id="default", session_id="session", role="assistant")
    monkeypatch.setattr(
        worker_module,
        "history_sources",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("full history converted")),
    )
    snapshot = SimpleNamespace(
        values={
            "input_source": source.model_dump(mode="json"),
            "messages": [
                HumanMessage(id="old-user", content="old"),
                AIMessage(id="old-assistant", content="old reply"),
                source.to_message(),
                assistant.to_message(),
            ],
        },
        config={"configurable": {"checkpoint_id": "checkpoint"}},
    )
    with closing(MemoryJobs(None)) as jobs:
        worker = MemoryWorker(jobs, Mock(), SimpleNamespace(user_id="default"), Mock(), 128)
        worker.register_input("session", source)
        worker.enqueue_completed("session", snapshot)
        job = jobs.get_next_due_job()
        assert (job["source_id"], job["checkpoint_id"]) == (source.id, "checkpoint")


def test_startup_recovers_only_registered_pending_source(tmp_path):
    source = new_source("current", user_id="default", session_id="thread-1")
    assistant = new_source("reply", user_id="default", session_id="thread-1", role="assistant")
    snapshot = SimpleNamespace(
        values={
            "input_source": source.model_dump(mode="json"),
            "messages": [source.to_message(), assistant.to_message()],
        },
        config={"configurable": {"checkpoint_id": "checkpoint-1"}},
        interrupts=[],
    )
    requested = []

    def read_snapshot(thread_id):
        requested.append(thread_id)
        return snapshot

    with closing(MemoryJobs(tmp_path / "jobs.sqlite")) as jobs:
        worker = MemoryWorker(jobs, Mock(), SimpleNamespace(user_id="default"), read_snapshot, 128)
        worker.register_input("thread-1", source)
        worker.recover_pending()
        assert requested == ["thread-1"]
        assert jobs.pending_sources() == []
        assert jobs.get_next_due_job()["source_id"] == source.id

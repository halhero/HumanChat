import time

from human_chat.memory.formation import FormationPlan
from human_chat.memory.jobs import MemoryJobs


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

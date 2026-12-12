"""Single-process durable maintenance jobs, owned by the application lifecycle."""

import sqlite3
import time
from pathlib import Path
from threading import RLock
from uuid import NAMESPACE_URL, uuid5


class MemoryJobs:
    def __init__(self, path: Path | None):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = RLock()
        self._db.execute("PRAGMA secure_delete=ON")
        self._db.execute("""CREATE TABLE IF NOT EXISTS memory_jobs (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, thread_id TEXT NOT NULL,
            checkpoint_id TEXT NOT NULL, source_id TEXT NOT NULL, source_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending', plan TEXT, attempts INTEGER NOT NULL DEFAULT 0,
            retry_at REAL NOT NULL DEFAULT 0, error TEXT, outcome TEXT)""")
        self._db.execute("""CREATE TABLE IF NOT EXISTS memory_pending_sources (
            source_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, thread_id TEXT NOT NULL,
            source_time TEXT NOT NULL)""")
        self._db.commit()

    def register_pending(self, *, user_id, thread_id, source_id, source_time):
        with self._lock, self._db:
            self._db.execute("""INSERT OR REPLACE INTO memory_pending_sources
                (source_id,user_id,thread_id,source_time) VALUES (?,?,?,?)""",
                (source_id, user_id, thread_id, str(source_time)))

    def pending_sources(self):
        with self._lock:
            return [dict(row) for row in self._db.execute(
                "SELECT * FROM memory_pending_sources ORDER BY source_time,source_id"
            ).fetchall()]

    def clear_pending(self, source_id):
        with self._lock, self._db:
            self._db.execute(
                "DELETE FROM memory_pending_sources WHERE source_id=?",
                (source_id,),
            )

    def promote_pending(self, source_id, checkpoint_id):
        with self._lock, self._db:
            source = self._db.execute(
                "SELECT * FROM memory_pending_sources WHERE source_id=?",
                (source_id,),
            ).fetchone()
            if source is None:
                return None
            job_id = uuid5(
                NAMESPACE_URL,
                f'memory-job:{source["user_id"]}:{source_id}',
            ).hex
            self._db.execute("""INSERT OR IGNORE INTO memory_jobs
                (id,user_id,thread_id,checkpoint_id,source_id,source_time)
                VALUES (?,?,?,?,?,?)""", (
                    job_id,
                    source["user_id"],
                    source["thread_id"],
                    checkpoint_id,
                    source_id,
                    source["source_time"],
                ))
            self._db.execute(
                "DELETE FROM memory_pending_sources WHERE source_id=?",
                (source_id,),
            )
            return job_id

    def get_next_due_job(self):
        with self._lock:
            row = self._db.execute("""SELECT * FROM memory_jobs
                WHERE status IN ('pending','planned') AND retry_at <= ? ORDER BY source_time,id LIMIT 1""",
                (time.time(),)).fetchone()
            return dict(row) if row else None

    def save_plan(self, job_id, plan):
        with self._lock, self._db:
            self._db.execute("UPDATE memory_jobs SET plan=?,status='planned' WHERE id=? AND status!='done'",
                             (plan.model_dump_json(), job_id))

    def finish(self, job_id, outcome):
        with self._lock, self._db:
            self._db.execute("UPDATE memory_jobs SET status='done',plan=NULL,error=NULL,outcome=? WHERE id=?",
                             (outcome, job_id))

    def failed(self, job):
        attempts = job["attempts"] + 1
        with self._lock, self._db:
            self._db.execute("""UPDATE memory_jobs SET attempts=?,status=CASE WHEN ? >= 3 THEN 'failed'
                    WHEN plan IS NOT NULL THEN 'planned' ELSE 'pending' END,
                    retry_at=?,error=? WHERE id=? AND status!='done'""",
                (attempts, attempts,
                 time.time() + 2 ** attempts, "maintenance_failed", job["id"]))

    def close(self):
        self._db.close()

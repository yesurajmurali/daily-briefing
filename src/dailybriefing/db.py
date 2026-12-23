"""Run-state and audit storage: Supabase Postgres, or in-memory for dry runs."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Protocol

from pydantic import BaseModel, Field

DB_URL_ENV = "SUPABASE_DB_URL"

# Statuses that mean "this story was handled" for ingestion dedup.
# 'error' (infrastructure failure) lets the story be retried.
RETRYABLE_STATUSES = frozenset({"error"})


class DatabaseConfigError(RuntimeError):
    pass


class RunRecord(BaseModel):
    run_date: date
    profile_id: str
    level: str
    story_hash: str
    status: str = "pending"
    stage: str | None = None
    privacy_status: str | None = None
    video_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def key(self) -> tuple[date, str, str, str]:
        return (self.run_date, self.profile_id, self.level, self.story_hash)


@dataclass
class AuditEntry:
    profile_id: str
    event: str
    status: str
    details: dict[str, Any]
    run_date: date | None = None
    level: str | None = None
    story_hash: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class Database(Protocol):
    def upsert_run(self, record: RunRecord) -> None: ...
    def get_run(self, run_date: date, profile_id: str, level: str, story_hash: str) -> RunRecord | None: ...
    def story_seen(self, profile_id: str, story_hash: str) -> bool: ...
    def list_runs(self, profile_id: str, run_date: date) -> list[RunRecord]: ...
    def write_audit_entry(
        self,
        *,
        profile_id: str,
        event: str,
        status: str,
        details: dict[str, Any] | None = None,
        run_date: date | None = None,
        level: str | None = None,
        story_hash: str | None = None,
    ) -> None: ...
    def purge_audit(self, profile_id: str, retention_days: int) -> int: ...
    def close(self) -> None: ...


class MemoryDatabase:
    """In-process storage used by --dry-run and tests. Nothing is persisted."""

    def __init__(self) -> None:
        self.runs: dict[tuple[date, str, str, str], RunRecord] = {}
        self.audit: list[AuditEntry] = []

    def upsert_run(self, record: RunRecord) -> None:
        self.runs[record.key] = record.model_copy(deep=True)

    def get_run(self, run_date: date, profile_id: str, level: str, story_hash: str) -> RunRecord | None:
        rec = self.runs.get((run_date, profile_id, level, story_hash))
        return rec.model_copy(deep=True) if rec else None

    def story_seen(self, profile_id: str, story_hash: str) -> bool:
        return any(
            r.profile_id == profile_id and r.story_hash == story_hash and r.status not in RETRYABLE_STATUSES
            for r in self.runs.values()
        )

    def list_runs(self, profile_id: str, run_date: date) -> list[RunRecord]:
        return [r.model_copy(deep=True) for r in self.runs.values()
                if r.profile_id == profile_id and r.run_date == run_date]

    def write_audit_entry(self, *, profile_id, event, status, details=None, run_date=None, level=None, story_hash=None) -> None:
        self.audit.append(
            AuditEntry(
                profile_id=profile_id,
                event=event,
                status=status,
                details=dict(details or {}),
                run_date=run_date,
                level=level,
                story_hash=story_hash,
            )
        )

    def purge_audit(self, profile_id: str, retention_days: int) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        before = len(self.audit)
        self.audit = [a for a in self.audit if not (a.profile_id == profile_id and a.created_at < cutoff)]
        return before - len(self.audit)

    def close(self) -> None:
        pass


class PostgresDatabase:
    def __init__(self, url: str) -> None:
        import psycopg  # imported lazily so tests don't need a server

        self._conn = psycopg.connect(url, autocommit=True, connect_timeout=15)

    def upsert_run(self, record: RunRecord) -> None:
        from psycopg.types.json import Jsonb

        self._conn.execute(
            """
            insert into runs (run_date, profile_id, level, story_hash, status, stage,
                              privacy_status, video_id, details)
            values (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            on conflict (run_date, profile_id, level, story_hash) do update set
                status = excluded.status,
                stage = excluded.stage,
                privacy_status = excluded.privacy_status,
                video_id = excluded.video_id,
                details = excluded.details,
                updated_at = now()
            """,
            (
                record.run_date,
                record.profile_id,
                record.level,
                record.story_hash,
                record.status,
                record.stage,
                record.privacy_status,
                record.video_id,
                Jsonb(record.details),
            ),
        )

    _COLUMNS = ["run_date", "profile_id", "level", "story_hash", "status", "stage", "privacy_status", "video_id", "details"]

    def get_run(self, run_date: date, profile_id: str, level: str, story_hash: str) -> RunRecord | None:
        row = self._conn.execute(
            f"select {', '.join(self._COLUMNS)} from runs "
            "where run_date = %s and profile_id = %s and level = %s and story_hash = %s",
            (run_date, profile_id, level, story_hash),
        ).fetchone()
        return RunRecord(**dict(zip(self._COLUMNS, row))) if row else None

    def list_runs(self, profile_id: str, run_date: date) -> list[RunRecord]:
        rows = self._conn.execute(
            f"select {', '.join(self._COLUMNS)} from runs where profile_id = %s and run_date = %s order by story_hash, level",
            (profile_id, run_date),
        ).fetchall()
        return [RunRecord(**dict(zip(self._COLUMNS, row))) for row in rows]

    def story_seen(self, profile_id: str, story_hash: str) -> bool:
        row = self._conn.execute(
            "select 1 from runs where profile_id = %s and story_hash = %s and status <> all(%s) limit 1",
            (profile_id, story_hash, list(RETRYABLE_STATUSES)),
        ).fetchone()
        return row is not None

    def write_audit_entry(self, *, profile_id, event, status, details=None, run_date=None, level=None, story_hash=None) -> None:
        from psycopg.types.json import Jsonb

        self._conn.execute(
            """
            insert into audit_log (profile_id, run_date, level, story_hash, event, status, details)
            values (%s, %s, %s, %s, %s, %s, %s)
            """,
            (profile_id, run_date, level, story_hash, event, status, Jsonb(details or {})),
        )

    def purge_audit(self, profile_id: str, retention_days: int) -> int:
        cur = self._conn.execute(
            "delete from audit_log where profile_id = %s and created_at < now() - make_interval(days => %s)",
            (profile_id, retention_days),
        )
        return cur.rowcount

    def close(self) -> None:
        self._conn.close()


def get_database(*, dry_run: bool) -> Database:
    """Dry runs never touch the real database; real runs require SUPABASE_DB_URL."""
    if dry_run:
        return MemoryDatabase()
    url = os.getenv(DB_URL_ENV)
    if not url:
        raise DatabaseConfigError(f"{DB_URL_ENV} is not set (required outside --dry-run)")
    return PostgresDatabase(url)

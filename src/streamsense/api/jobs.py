"""SQLite-backed job queue and stage status persistence via SQLAlchemy.

Why this design:
    * Video pipelines run asynchronously after upload. Persisting job and per-stage
      records in SQLite ensures job state survives worker restarts without requiring
      an external Redis/Celery broker on a laptop or free-tier server.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from streamsense.schemas import JobStatus, JobStatusResponse, StageRecord


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class _Base(DeclarativeBase):
    pass


class JobRow(_Base):
    """ORM model storing a single video-processing job."""

    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    video_id: Mapped[str] = mapped_column(String(128), index=True)
    input_path: Mapped[str] = mapped_column(Text)
    output_dir: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(24), default=JobStatus.QUEUED.value)
    created_at: Mapped[str] = mapped_column(String(48))
    updated_at: Mapped[str] = mapped_column(String(48))
    stages_json: Mapped[str] = mapped_column(Text, default="{}")
    manifest_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class JobStore:
    """Thread-safe SQLite CRUD wrapper around :class:`JobRow`."""

    def __init__(self, db_path: str | Path) -> None:
        db = Path(db_path)
        db.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db
        self.engine = create_engine(
            f"sqlite:///{db.resolve().as_posix()}",
            connect_args={"check_same_thread": False},
            future=True,
        )
        _Base.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self._lock = threading.Lock()

    def close(self) -> None:
        self.engine.dispose()

    def _row_to_schema(self, row: JobRow) -> JobStatusResponse:
        raw_stages = json.loads(row.stages_json or "{}")
        stages = {k: StageRecord.model_validate(v) for k, v in raw_stages.items()}
        return JobStatusResponse(
            job_id=row.job_id,
            video_id=row.video_id,
            status=JobStatus(row.status),
            created_at=row.created_at,
            updated_at=row.updated_at,
            error=row.error,
            stages=stages,
            manifest_path=row.manifest_path,
        )

    def create_job(
        self,
        job_id: str,
        video_id: str,
        input_path: str | Path,
        output_dir: str | Path,
    ) -> JobStatusResponse:
        now = _utc_now_iso()
        with self._lock, Session(self.engine) as sess:
            row = JobRow(
                job_id=job_id,
                video_id=video_id,
                input_path=str(input_path),
                output_dir=str(output_dir),
                status=JobStatus.QUEUED.value,
                created_at=now,
                updated_at=now,
                stages_json="{}",
            )
            sess.add(row)
            sess.commit()
            sess.refresh(row)
            return self._row_to_schema(row)

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        manifest_path: str | Path | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock, Session(self.engine) as sess:
            row = sess.get(JobRow, job_id)
            if row is None:
                return
            row.status = status.value
            row.updated_at = _utc_now_iso()
            if manifest_path is not None:
                row.manifest_path = str(manifest_path)
            if error is not None:
                row.error = error
            sess.commit()

    def update_stage(self, job_id: str, stage_name: str, record: StageRecord) -> None:
        with self._lock, Session(self.engine) as sess:
            row = sess.get(JobRow, job_id)
            if row is None:
                return
            stages = json.loads(row.stages_json or "{}")
            stages[stage_name] = record.model_dump()
            row.stages_json = json.dumps(stages)
            row.updated_at = _utc_now_iso()
            sess.commit()

    def get_job(self, job_id: str) -> JobStatusResponse | None:
        with self._lock, Session(self.engine) as sess:
            row = sess.get(JobRow, job_id)
            return self._row_to_schema(row) if row is not None else None

    def get_input_path(self, job_id: str) -> Path | None:
        with self._lock, Session(self.engine) as sess:
            row = sess.get(JobRow, job_id)
            return Path(row.input_path) if row is not None else None

    def list_jobs(self, limit: int = 50) -> list[JobStatusResponse]:
        with self._lock, Session(self.engine) as sess:
            stmt = select(JobRow).order_by(JobRow.created_at.desc()).limit(limit)
            rows = sess.scalars(stmt).all()
            return [self._row_to_schema(r) for r in rows]

    def count_jobs(self) -> int:
        with self._lock, Session(self.engine) as sess:
            count = sess.scalar(select(func.count()).select_from(JobRow))
            return int(count or 0)

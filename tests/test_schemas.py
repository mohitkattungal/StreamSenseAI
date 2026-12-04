import pytest
from pydantic import ValidationError

from streamsense.schemas import JobStatus, Shot


def test_shot_duration() -> None:
    s = Shot(shot_id=0, start_s=1.0, end_s=3.5, start_frame=25, end_frame=87)
    assert s.duration_s == pytest.approx(2.5)


def test_shot_rejects_reversed_times() -> None:
    with pytest.raises(ValidationError):
        Shot(shot_id=0, start_s=3.0, end_s=1.0, start_frame=75, end_frame=25)


def test_job_status_has_partial() -> None:
    assert JobStatus.PARTIAL.value == "partial"

import json
import logging

from streamsense.logging_setup import JsonFormatter, job_context, setup_logging


def test_json_formatter_includes_job_id() -> None:
    rec = logging.LogRecord("t", logging.INFO, __file__, 1, "hello %s", ("x",), None)
    with job_context("job-123"):
        out = json.loads(JsonFormatter().format(rec))
    assert out["msg"] == "hello x"
    assert out["job_id"] == "job-123"


def test_job_id_absent_outside_context() -> None:
    rec = logging.LogRecord("t", logging.INFO, __file__, 1, "m", (), None)
    assert "job_id" not in json.loads(JsonFormatter().format(rec))


def test_setup_logging_is_idempotent() -> None:
    setup_logging("DEBUG", json_logs=True)
    setup_logging("INFO")
    assert len(logging.getLogger().handlers) == 1

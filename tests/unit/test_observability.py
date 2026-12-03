from datetime import UTC, datetime

from underwriting.models import ModelUsage
from underwriting.observability import AttemptRecord, jsonl_writer

RECORD = AttemptRecord(
    case_id="APP-002",
    run_id="run-1",
    thread_id="APP-002:run-1",
    trace_id=None,
    stage="intake",
    attempt=1,
    started_at=datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC),
    ended_at=datetime(2026, 12, 3, 12, 0, 2, tzinfo=UTC),
    duration_ms=2000.0,
    status="success",
    input={"case_id": "APP-002"},
    output={"validation_issues": []},
    prompt_version="intake_v1",
    usage=[ModelUsage(model="claude-opus-5", input_tokens=900, output_tokens=150)],
)


def test_jsonl_writer_appends_one_line_per_record(tmp_path):
    path = tmp_path / "traces.jsonl"
    write = jsonl_writer(path)

    write(RECORD)
    write(RECORD)

    assert len(path.read_text().splitlines()) == 2


def test_jsonl_writer_line_reads_back_as_the_record(tmp_path):
    path = tmp_path / "traces.jsonl"

    jsonl_writer(path)(RECORD)

    assert AttemptRecord.model_validate_json(path.read_text().splitlines()[0]) == RECORD


def test_jsonl_writer_keeps_earlier_runs(tmp_path):
    path = tmp_path / "traces.jsonl"
    jsonl_writer(path)(RECORD)

    jsonl_writer(path)(RECORD)

    assert len(path.read_text().splitlines()) == 2


def test_jsonl_writer_creates_the_directory(tmp_path):
    path = tmp_path / "artifacts" / "traces.jsonl"

    jsonl_writer(path)(RECORD)

    assert path.exists()

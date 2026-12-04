"""Tests for recommendation execution traces (Batch 6.1)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pytest

from src.strategy.trace import (
    StageTrace,
    TraceStatus,
    TraceValidationError,
    redact_sensitive_text,
)


def make_trace(**overrides: object) -> StageTrace:
    values: dict[str, object] = {
        "stage_name": "recall",
        "status": TraceStatus.SUCCESS,
    }
    values.update(overrides)
    return StageTrace(**values)  # type: ignore[arg-type]


def test_success_trace_construction() -> None:
    started = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    trace = make_trace(
        started_at=started,
        duration_ms=12.5,
        input_count=100,
        output_count=80,
        metadata={"source": "popular"},
    )

    assert trace.status is TraceStatus.SUCCESS
    assert trace.duration_ms == 12.5
    assert trace.input_count == 100
    assert trace.output_count == 80


def test_trace_to_dict_is_json_serializable() -> None:
    trace = make_trace(
        started_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        duration_ms=12,
    )

    payload = trace.to_dict()

    assert payload["status"] == "success"
    assert payload["duration_ms"] == 12.0
    assert payload["started_at"] == "2026-01-02T03:04:05+00:00"
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize(
    "status",
    [TraceStatus.SKIPPED, TraceStatus.DEGRADED, "skipped", "degraded"],
)
def test_non_failure_statuses_are_supported(status: object) -> None:
    trace = make_trace(status=status)

    assert trace.status in {TraceStatus.SKIPPED, TraceStatus.DEGRADED}


def test_failed_trace_requires_error_information() -> None:
    with pytest.raises(TraceValidationError, match="failed stage"):
        make_trace(status=TraceStatus.FAILED)


def test_failed_trace_with_error_type() -> None:
    trace = make_trace(
        status=TraceStatus.FAILED,
        error_type="TimeoutError",
        error_message="recall stage timed out",
    )

    assert trace.error_type == "TimeoutError"


def test_failed_trace_with_only_error_message() -> None:
    trace = make_trace(status=TraceStatus.FAILED, error_message="recall failed")

    assert trace.error_message == "recall failed"


def test_unknown_status_rejected() -> None:
    with pytest.raises(TraceValidationError, match="Unknown trace status"):
        make_trace(status="exploded")


@pytest.mark.parametrize("duration", [-1.0, -0.001, math.nan, math.inf])
def test_trace_rejects_invalid_duration(duration: float) -> None:
    with pytest.raises(TraceValidationError, match="duration_ms"):
        make_trace(duration_ms=duration)


@pytest.mark.parametrize("duration", [True, "12"])
def test_trace_rejects_non_numeric_duration(duration: object) -> None:
    with pytest.raises(TraceValidationError, match="duration_ms"):
        make_trace(duration_ms=duration)


@pytest.mark.parametrize("count_field", ["input_count", "output_count"])
@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_trace_rejects_invalid_counts(count_field: str, value: object) -> None:
    with pytest.raises(TraceValidationError, match=count_field):
        make_trace(**{count_field: value})


@pytest.mark.parametrize(
    ("message", "secret"),
    [
        ("password=hunter2", "hunter2"),
        ("api_key: abc123", "abc123"),
        ("Authorization: Bearer tokenvalue", "tokenvalue"),
        ("request failed with sk-abcdefgh12345", "sk-abcdefgh12345"),
    ],
)
def test_trace_redacts_sensitive_error_messages(message: str, secret: str) -> None:
    trace = make_trace(
        status=TraceStatus.DEGRADED,
        error_type="RuntimeError",
        error_message=message,
    )

    assert secret not in trace.error_message
    assert "***" in trace.error_message


def test_redact_leaves_plain_messages_unchanged() -> None:
    assert redact_sensitive_text("connection refused") == "connection refused"
    assert redact_sensitive_text("unknown user 42") == "unknown user 42"


def test_trace_metadata_cannot_override_core_fields() -> None:
    with pytest.raises(TraceValidationError, match="must not override"):
        make_trace(metadata={"status": "success"})


def test_trace_rejects_invalid_started_at() -> None:
    with pytest.raises(TraceValidationError, match="started_at"):
        make_trace(started_at="2026-01-02T03:04:05")


@pytest.mark.parametrize("value", ["", "   "])
def test_trace_rejects_blank_error_type(value: str) -> None:
    with pytest.raises(TraceValidationError, match="error_type"):
        make_trace(status=TraceStatus.FAILED, error_type=value)

"""Execution trace records for the recommendation strategy layer."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from numbers import Real
from typing import Any


class TraceValidationError(ValueError):
    """Raised when a stage trace record is invalid."""


class TraceStatus(StrEnum):
    """Outcome of one recommendation stage."""

    SUCCESS = "success"
    SKIPPED = "skipped"
    FAILED = "failed"
    DEGRADED = "degraded"


_FIELDS = frozenset(
    {
        "stage_name",
        "status",
        "started_at",
        "duration_ms",
        "input_count",
        "output_count",
        "error_type",
        "error_message",
        "metadata",
    }
)

_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|apikey|access[_-]?token"
    r"|auth[_-]?token|token|authorization)(\s*[:=]\s*)(\S+)"
)
_BEARER_TOKEN = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]+")
_KEY_PREFIX = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}\b")


def redact_sensitive_text(text: str) -> str:
    """Mask common credential patterns so traces are safe to persist."""
    redacted = _BEARER_TOKEN.sub(lambda match: f"{match.group(1)} ***", text)
    redacted = _SENSITIVE_ASSIGNMENT.sub(
        lambda match: f"{match.group(1)}{match.group(2)}***", redacted
    )
    return _KEY_PREFIX.sub("***", redacted)


def _require_int_or_none(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TraceValidationError(
            f"{name} must be an integer or None, got {type(value).__name__}"
        )
    if value < 0:
        raise TraceValidationError(f"{name} must be non-negative, got {value}")
    return value


def _require_duration(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TraceValidationError(
            f"duration_ms must be a number or None, got {type(value).__name__}"
        )
    duration = float(value)
    if not math.isfinite(duration) or duration < 0:
        raise TraceValidationError(
            f"duration_ms must be finite and non-negative, got {duration}"
        )
    return duration


def _require_optional_text(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TraceValidationError(f"{name} must be a non-empty string or None")
    return value


def _require_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TraceValidationError(
            f"metadata must be a mapping, got {type(value).__name__}"
        )
    metadata = dict(value)
    for key in metadata:
        if not isinstance(key, str):
            raise TraceValidationError("metadata keys must be strings")
        if key in _FIELDS:
            raise TraceValidationError(
                f"metadata must not override core trace field {key!r}"
            )
    return metadata


@dataclass(frozen=True)
class StageTrace:
    """One stage record: success, skipped, failed, or degraded."""

    stage_name: str
    status: TraceStatus
    started_at: datetime | None = None
    duration_ms: float | None = None
    input_count: int | None = None
    output_count: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.stage_name, str) or not self.stage_name.strip():
            raise TraceValidationError("stage_name must be a non-empty string")
        try:
            status = TraceStatus(self.status)
        except ValueError as exc:
            allowed = ", ".join(item.value for item in TraceStatus)
            raise TraceValidationError(
                f"Unknown trace status {self.status!r}; expected one of {allowed}"
            ) from exc
        object.__setattr__(self, "status", status)
        if self.started_at is not None and not isinstance(self.started_at, datetime):
            raise TraceValidationError("started_at must be a datetime or None")
        object.__setattr__(self, "duration_ms", _require_duration(self.duration_ms))
        object.__setattr__(
            self, "input_count", _require_int_or_none("input_count", self.input_count)
        )
        object.__setattr__(
            self,
            "output_count",
            _require_int_or_none("output_count", self.output_count),
        )
        error_type = _require_optional_text("error_type", self.error_type)
        object.__setattr__(self, "error_type", error_type)
        error_message = _require_optional_text("error_message", self.error_message)
        if error_message is not None:
            error_message = redact_sensitive_text(error_message)
        object.__setattr__(self, "error_message", error_message)
        if status is TraceStatus.FAILED and not (error_type or error_message):
            raise TraceValidationError(
                "failed stage traces must record error_type or error_message"
            )
        object.__setattr__(self, "metadata", _require_metadata(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly, log-safe representation."""
        return {
            "stage_name": self.stage_name,
            "status": self.status.value,
            "started_at": (
                self.started_at.isoformat() if self.started_at is not None else None
            ),
            "duration_ms": self.duration_ms,
            "input_count": self.input_count,
            "output_count": self.output_count,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "metadata": dict(self.metadata),
        }

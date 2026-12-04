"""User state identification for the recommendation strategy layer.

Batch 6.2.1 introduces a small, dependency-free classifier that maps two
Train-only statistics (total available history and positive history) to one
of three user states. The classifier performs no data loading, touches no
Validation/Test data, and never executes recall or ranking logic; it only
normalizes and validates its inputs and applies configured thresholds.

State definitions (``user_history_count`` is the request-time available
history, never the final Train count unless the request happens at the end
of Train):

- ``COLD_START``       : no available history (count == 0).
- ``LOW_ACTIVITY``     : some history but either the count is at or below
  ``low_activity_max_history`` or the positive count is below
  ``min_positive_history``. A user with history but no positive feedback
  cannot benefit from collaborative filtering and is therefore low-activity.
- ``NORMAL_ACTIVITY``  : history above ``low_activity_max_history`` and at
  least ``min_positive_history`` positive interactions.

The cold-start threshold is intentionally fixed at zero: allowing it to be
configured to a positive value would mislabel users with history as
cold-start, which the Batch 6.2.0 audit explicitly forbids.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from src.utils.config import Config


class UserStateError(ValueError):
    """Raised when user-state configuration or inputs are invalid."""


class UserState(StrEnum):
    """Request-time user activity state.

    Values are stable lowercase strings so they can be written directly into
    ``RecommendationContext.user_activity_level`` and serialized without
    further conversion.
    """

    COLD_START = "cold_start"
    LOW_ACTIVITY = "low_activity"
    NORMAL_ACTIVITY = "normal_activity"


_KNOWN_USER_STATE_FIELDS = frozenset(
    {"low_activity_max_history", "min_positive_history"}
)


def _require_int(name: str, value: Any, *, minimum: int) -> int:
    """Return a non-bool int that satisfies ``minimum``; raise otherwise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise UserStateError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise UserStateError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class UserStateConfig:
    """Thresholds for user-state classification.

    ``low_activity_max_history`` is the inclusive upper bound on available
    history that still counts as low-activity; ``min_positive_history`` is
    the inclusive minimum positive count required for normal activity. Both
    come from the Batch 6.2.0 Train distribution audit and must remain
    configurable.
    """

    low_activity_max_history: int = 20
    min_positive_history: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "low_activity_max_history",
            _require_int(
                "low_activity_max_history",
                self.low_activity_max_history,
                minimum=0,
            ),
        )
        object.__setattr__(
            self,
            "min_positive_history",
            _require_int("min_positive_history", self.min_positive_history, minimum=1),
        )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> UserStateConfig:
        """Build a config from one mapping, rejecting unknown keys."""
        if not isinstance(values, Mapping):
            raise UserStateError(
                f"user_state config must be a mapping, got {type(values).__name__}"
            )
        unknown = sorted(set(values) - _KNOWN_USER_STATE_FIELDS)
        if unknown:
            raise UserStateError(f"Unknown user_state config fields: {unknown}")
        return cls(**dict(values))

    @classmethod
    def from_config(cls, config: Config | Mapping[str, Any]) -> UserStateConfig:
        """Read the optional ``user_state`` section of a config mapping.

        When the section is absent the documented defaults are returned. This
        mirrors ``StrategyConfig.from_config`` so callers can load
        ``configs/strategy.yaml`` via the existing ``Config`` loader and pass
        it through unchanged.
        """
        if not isinstance(config, Mapping):
            raise UserStateError(
                f"base config must be a mapping, got {type(config).__name__}"
            )
        section = config.get("user_state")
        if section is None:
            return cls()
        if not isinstance(section, Mapping):
            raise UserStateError("base config 'user_state' section must be a mapping")
        return cls.from_mapping(section)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly configuration snapshot."""
        return {
            "low_activity_max_history": self.low_activity_max_history,
            "min_positive_history": self.min_positive_history,
        }


@dataclass(frozen=True)
class UserStateRecord:
    """One user's request-time history statistics.

    A plain data carrier so ``classify_many`` can accept structured input
    without exposing user identities or other personal attributes.
    """

    user_history_count: int
    user_positive_history_count: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "user_history_count",
            _require_int("user_history_count", self.user_history_count, minimum=0),
        )
        object.__setattr__(
            self,
            "user_positive_history_count",
            _require_int(
                "user_positive_history_count",
                self.user_positive_history_count,
                minimum=0,
            ),
        )
        if self.user_positive_history_count > self.user_history_count:
            raise UserStateError(
                "user_positive_history_count must not exceed user_history_count"
            )


class UserStateClassifier:
    """Map two history statistics to a :class:`UserState`.

    The classifier is stateless aside from its validated thresholds; it never
    accesses the database, parquet files, training matrices, or
    Validation/Test data. Callers are responsible for computing the two
    counts at the request time point using only data available before that
    point.
    """

    def __init__(self, config: UserStateConfig | None = None) -> None:
        self.config = config or UserStateConfig()

    def classify(
        self,
        user_history_count: int,
        user_positive_history_count: int,
    ) -> UserState:
        """Return the state for one user's request-time statistics."""
        history = _require_int("user_history_count", user_history_count, minimum=0)
        positive = _require_int(
            "user_positive_history_count",
            user_positive_history_count,
            minimum=0,
        )
        if positive > history:
            raise UserStateError(
                "user_positive_history_count must not exceed user_history_count"
            )
        return self._classify_validated(history, positive)

    def classify_record(self, record: UserStateRecord) -> UserState:
        """Return the state for a validated :class:`UserStateRecord`."""
        return self._classify_validated(
            record.user_history_count, record.user_positive_history_count
        )

    def classify_many(
        self,
        records: Sequence[UserStateRecord],
    ) -> list[UserState]:
        """Classify a sequence of records, preserving order.

        A single invalid record aborts the whole call; nothing is silently
        skipped and no missing counts are imputed.
        """
        if isinstance(records, (str, bytes)):
            raise UserStateError(
                "classify_many requires a sequence of records, not a string"
            )
        if not isinstance(records, Sequence):
            raise UserStateError(
                f"records must be a sequence, got {type(records).__name__}"
            )
        return [self.classify_record(record) for record in records]

    def _classify_validated(
        self,
        history: int,
        positive: int,
    ) -> UserState:
        if history == 0:
            return UserState.COLD_START
        if (
            history <= self.config.low_activity_max_history
            or positive < self.config.min_positive_history
        ):
            return UserState.LOW_ACTIVITY
        return UserState.NORMAL_ACTIVITY

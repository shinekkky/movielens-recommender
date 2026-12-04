"""Tests for user state identification (Batch 6.2.1)."""

from __future__ import annotations

import json

import pytest

from src.strategy.context import RecommendationContext
from src.strategy.sources import RecallSource
from src.strategy.user_state import (
    UserState,
    UserStateClassifier,
    UserStateConfig,
    UserStateError,
    UserStateRecord,
)
from src.utils.config import Config

# --------------------------------------------------------------------------- #
# UserState enum
# --------------------------------------------------------------------------- #


def test_user_state_values_are_stable_lowercase_strings() -> None:
    assert UserState.COLD_START == "cold_start"
    assert UserState.LOW_ACTIVITY == "low_activity"
    assert UserState.NORMAL_ACTIVITY == "normal_activity"
    assert {state.value for state in UserState} == {
        "cold_start",
        "low_activity",
        "normal_activity",
    }


def test_user_state_serializes_to_value_string() -> None:
    assert json.dumps(UserState.NORMAL_ACTIVITY) == json.dumps("normal_activity")


# --------------------------------------------------------------------------- #
# UserStateConfig
# --------------------------------------------------------------------------- #


def test_default_config_matches_audit_thresholds() -> None:
    config = UserStateConfig()

    assert config.low_activity_max_history == 20
    assert config.min_positive_history == 1


@pytest.mark.parametrize(
    "field, value",
    [
        ("low_activity_max_history", -1),
        ("low_activity_max_history", True),
        ("low_activity_max_history", "20"),
        ("low_activity_max_history", 20.0),
        ("min_positive_history", 0),
        ("min_positive_history", -1),
        ("min_positive_history", True),
        ("min_positive_history", "1"),
        ("min_positive_history", 1.0),
    ],
)
def test_config_rejects_invalid_thresholds(field: str, value: object) -> None:
    with pytest.raises(UserStateError, match=field):
        UserStateConfig(**{field: value})


def test_config_allows_zero_low_activity_max_history() -> None:
    config = UserStateConfig(low_activity_max_history=0)

    assert config.low_activity_max_history == 0


def test_from_mapping_reads_thresholds() -> None:
    config = UserStateConfig.from_mapping(
        {"low_activity_max_history": 50, "min_positive_history": 2}
    )

    assert config.low_activity_max_history == 50
    assert config.min_positive_history == 2


def test_from_mapping_rejects_unknown_fields() -> None:
    with pytest.raises(UserStateError, match="Unknown user_state config fields"):
        UserStateConfig.from_mapping({"cold_start_max_history": 0})


def test_from_mapping_rejects_non_mapping() -> None:
    with pytest.raises(UserStateError, match="must be a mapping"):
        UserStateConfig.from_mapping([("low_activity_max_history", 20)])  # type: ignore[arg-type]


def test_from_config_reads_user_state_section() -> None:
    base = Config(
        {"user_state": {"low_activity_max_history": 30, "min_positive_history": 5}}
    )

    config = UserStateConfig.from_config(base)

    assert config.low_activity_max_history == 30
    assert config.min_positive_history == 5


def test_from_config_without_section_uses_defaults() -> None:
    assert UserStateConfig.from_config(Config({})) == UserStateConfig()


def test_from_config_rejects_non_mapping_section() -> None:
    with pytest.raises(UserStateError, match="must be a mapping"):
        UserStateConfig.from_config({"user_state": "invalid"})


def test_from_config_rejects_non_mapping_base() -> None:
    with pytest.raises(UserStateError, match="base config must be a mapping"):
        UserStateConfig.from_config(["user_state"])  # type: ignore[arg-type]


def test_config_to_dict_is_json_serializable() -> None:
    payload = UserStateConfig(low_activity_max_history=15, min_positive_history=2)
    raw = payload.to_dict()

    assert raw == {
        "low_activity_max_history": 15,
        "min_positive_history": 2,
    }
    assert json.loads(json.dumps(raw)) == raw


def test_strategy_yaml_loads_audit_thresholds() -> None:
    from src.utils.config import load_config

    config = UserStateConfig.from_config(load_config("configs/strategy.yaml"))

    assert config.low_activity_max_history == 20
    assert config.min_positive_history == 1


# --------------------------------------------------------------------------- #
# UserStateRecord
# --------------------------------------------------------------------------- #


def test_record_validates_counts() -> None:
    record = UserStateRecord(10, 3)

    assert record.user_history_count == 10
    assert record.user_positive_history_count == 3


@pytest.mark.parametrize(
    "history, positive",
    [
        (-1, 0),
        (0, -1),
        (True, 0),
        (0, True),
        ("5", 0),
        (5, "2"),
        (5.0, 0),
        (5, 2.0),
    ],
)
def test_record_rejects_invalid_counts(history: object, positive: object) -> None:
    with pytest.raises(UserStateError):
        UserStateRecord(history, positive)  # type: ignore[arg-type]


def test_record_rejects_positive_exceeding_history() -> None:
    with pytest.raises(UserStateError, match="must not exceed"):
        UserStateRecord(3, 4)


# --------------------------------------------------------------------------- #
# UserStateClassifier.classify
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "history, positive, expected",
    [
        (0, 0, UserState.COLD_START),
        (1, 0, UserState.LOW_ACTIVITY),
        (1, 1, UserState.LOW_ACTIVITY),
        (20, 1, UserState.LOW_ACTIVITY),
        (21, 0, UserState.LOW_ACTIVITY),
        (21, 1, UserState.NORMAL_ACTIVITY),
        (52, 0, UserState.LOW_ACTIVITY),
        (76, 47, UserState.NORMAL_ACTIVITY),
        (16, 11, UserState.LOW_ACTIVITY),
        (1851, 1206, UserState.NORMAL_ACTIVITY),
    ],
)
def test_classify_basic_cases(history: int, positive: int, expected: UserState) -> None:
    classifier = UserStateClassifier()

    assert classifier.classify(history, positive) is expected


def test_classify_threshold_boundary_at_max_history() -> None:
    classifier = UserStateClassifier(UserStateConfig(low_activity_max_history=20))

    assert classifier.classify(20, 5) is UserState.LOW_ACTIVITY
    assert classifier.classify(21, 5) is UserState.NORMAL_ACTIVITY


def test_classify_threshold_boundary_at_min_positive() -> None:
    classifier = UserStateClassifier(UserStateConfig(min_positive_history=1))

    assert classifier.classify(100, 0) is UserState.LOW_ACTIVITY
    assert classifier.classify(100, 1) is UserState.NORMAL_ACTIVITY


def test_classify_positive_equals_history() -> None:
    classifier = UserStateClassifier()

    assert classifier.classify(5, 5) is UserState.LOW_ACTIVITY
    assert classifier.classify(50, 50) is UserState.NORMAL_ACTIVITY


@pytest.mark.parametrize(
    "history, positive",
    [
        (-1, 0),
        (0, -1),
        (-5, -5),
    ],
)
def test_classify_rejects_negative_inputs(history: object, positive: object) -> None:
    classifier = UserStateClassifier()

    with pytest.raises(UserStateError, match="must be >= 0"):
        classifier.classify(history, positive)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "history, positive",
    [
        (True, 0),
        (0, True),
        (10, True),
    ],
)
def test_classify_rejects_bool_inputs(history: object, positive: object) -> None:
    classifier = UserStateClassifier()

    with pytest.raises(UserStateError, match="must be an integer"):
        classifier.classify(history, positive)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "history, positive",
    [
        (10.0, 0),
        (10, 2.0),
        ("10", 0),
        (10, "2"),
        (None, 0),
        (10, None),
    ],
)
def test_classify_rejects_non_int_types(history: object, positive: object) -> None:
    classifier = UserStateClassifier()

    with pytest.raises(UserStateError, match="must be an integer"):
        classifier.classify(history, positive)  # type: ignore[arg-type]


def test_classify_rejects_positive_exceeding_history() -> None:
    classifier = UserStateClassifier()

    with pytest.raises(UserStateError, match="must not exceed"):
        classifier.classify(3, 4)


def test_classify_uses_config_thresholds() -> None:
    classifier = UserStateClassifier(
        UserStateConfig(low_activity_max_history=50, min_positive_history=10)
    )

    assert classifier.classify(0, 0) is UserState.COLD_START
    assert classifier.classify(40, 20) is UserState.LOW_ACTIVITY
    assert classifier.classify(60, 5) is UserState.LOW_ACTIVITY
    assert classifier.classify(60, 10) is UserState.NORMAL_ACTIVITY


def test_classify_record_matches_classify() -> None:
    classifier = UserStateClassifier()
    record = UserStateRecord(76, 47)

    assert classifier.classify_record(record) == classifier.classify(76, 47)


# --------------------------------------------------------------------------- #
# UserStateClassifier.classify_many
# --------------------------------------------------------------------------- #


def test_classify_many_preserves_order() -> None:
    classifier = UserStateClassifier()
    records = [
        UserStateRecord(0, 0),
        UserStateRecord(20, 1),
        UserStateRecord(76, 47),
    ]

    states = classifier.classify_many(records)

    assert states == [
        UserState.COLD_START,
        UserState.LOW_ACTIVITY,
        UserState.NORMAL_ACTIVITY,
    ]


def test_classify_many_empty_input_returns_empty() -> None:
    assert UserStateClassifier().classify_many([]) == []


def test_classify_many_matches_per_record_classify() -> None:
    classifier = UserStateClassifier()
    records = [
        UserStateRecord(0, 0),
        UserStateRecord(1, 0),
        UserStateRecord(1, 1),
        UserStateRecord(20, 1),
        UserStateRecord(21, 0),
        UserStateRecord(21, 1),
        UserStateRecord(52, 0),
        UserStateRecord(76, 47),
    ]

    assert classifier.classify_many(records) == [
        classifier.classify(r.user_history_count, r.user_positive_history_count)
        for r in records
    ]


def test_classify_many_does_not_silently_skip_invalid_record() -> None:
    classifier = UserStateClassifier()

    with pytest.raises(UserStateError, match="must not exceed"):
        classifier.classify_many(
            [
                UserStateRecord(10, 5),
                UserStateRecord(3, 4),  # invalid: positive exceeds history
            ]
        )


def test_classify_many_rejects_string_input() -> None:
    with pytest.raises(UserStateError, match="not a string"):
        UserStateClassifier().classify_many("not-a-sequence")  # type: ignore[arg-type]


def test_classify_many_rejects_non_sequence() -> None:
    with pytest.raises(UserStateError, match="must be a sequence"):
        UserStateClassifier().classify_many({0: UserStateRecord(1, 1)})  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# State changes over time (no future data)
# --------------------------------------------------------------------------- #


def test_state_changes_as_history_grows() -> None:
    """Same user transitions cold -> low -> normal as history accumulates."""
    classifier = UserStateClassifier()

    assert classifier.classify(0, 0) is UserState.COLD_START
    assert classifier.classify(5, 1) is UserState.LOW_ACTIVITY
    assert classifier.classify(20, 5) is UserState.LOW_ACTIVITY
    assert classifier.classify(21, 1) is UserState.NORMAL_ACTIVITY
    assert classifier.classify(100, 30) is UserState.NORMAL_ACTIVITY


# --------------------------------------------------------------------------- #
# RecommendationContext integration
# --------------------------------------------------------------------------- #


def _make_context(activity_level: str) -> RecommendationContext:
    return RecommendationContext(
        user_id=1,
        user_history_count=10,
        user_positive_history_count=5,
        candidate_count=0,
        request_top_k=10,
        available_recall_sources=(RecallSource.POPULAR,),
        user_activity_level=activity_level,
    )


@pytest.mark.parametrize(
    "state",
    [
        UserState.COLD_START,
        UserState.LOW_ACTIVITY,
        UserState.NORMAL_ACTIVITY,
    ],
)
def test_user_state_value_writes_into_context_activity_level(
    state: UserState,
) -> None:
    context = _make_context(state.value)

    assert context.user_activity_level == state.value


def test_context_to_dict_serializes_activity_level() -> None:
    context = _make_context(UserState.NORMAL_ACTIVITY.value)

    payload = context.to_dict()
    assert payload["user_activity_level"] == "normal_activity"
    assert json.loads(json.dumps(payload)) == payload


def test_context_other_fields_are_not_affected_by_activity_level() -> None:
    base = RecommendationContext(
        user_id=42,
        user_history_count=76,
        user_positive_history_count=47,
        candidate_count=3,
        request_top_k=20,
        available_recall_sources=(RecallSource.POPULAR, RecallSource.ITEM_CF),
    )

    with_state = RecommendationContext(
        user_id=base.user_id,
        user_history_count=base.user_history_count,
        user_positive_history_count=base.user_positive_history_count,
        candidate_count=base.candidate_count,
        request_top_k=base.request_top_k,
        available_recall_sources=base.available_recall_sources,
        user_activity_level=UserState.NORMAL_ACTIVITY.value,
    )

    assert with_state.user_id == base.user_id
    assert with_state.user_history_count == base.user_history_count
    assert with_state.user_positive_history_count == base.user_positive_history_count
    assert with_state.candidate_count == base.candidate_count
    assert with_state.request_top_k == base.request_top_k
    assert with_state.available_recall_sources == base.available_recall_sources
    assert with_state.user_activity_level == "normal_activity"
    assert base.user_activity_level is None

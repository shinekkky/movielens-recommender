"""Experiment tracking and Batch 4 config validation tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from src.evaluation.experiment import (
    ExperimentTracker,
    dataset_versions,
    new_experiment_id,
    validate_batch4_config,
)


def _mutated_config(config, section: str, key: str, value) -> object:
    values = json.loads(json.dumps(dict(config)))
    if isinstance(key, tuple):
        target = values[section]
        for intermediate in key[:-1]:
            target = target[intermediate]
        target[key[-1]] = value
    else:
        values[section][key] = value
    from src.utils.config import Config

    return Config(values, root=config.root)


def test_experiment_id_is_unique() -> None:
    ids = {new_experiment_id() for _ in range(100)}

    assert len(ids) == 100
    assert all(len(value) == 32 for value in ids)


def test_tracker_records_config_and_provenance(config, tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp")
    tracker.start(config, mode="full", parameters={"als": {"factors": 64}})

    assert tracker.record["mode"] == "full"
    assert tracker.record["parameters"]["als"]["factors"] == 64
    assert tracker.record["random_state"] == int(config["project"]["seed"])
    assert tracker.record["dataset_version"].startswith("movielens-1m@")
    assert tracker.record["split_version"].startswith("user-temporal-")
    tracker.close()


def test_tracker_serializes_config_snapshot(config, tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp")
    tracker.start(config, mode="quick", parameters={})

    snapshot = tracker.record["config_snapshot"]
    serialized = json.dumps(snapshot)
    assert json.loads(serialized)["project"]["name"] == config["project"]["name"]
    tracker.close()


def test_tracker_writes_experiment_json(config, tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp")
    tracker.start(config, mode="full", parameters={})
    tracker.add_algorithm_record({"algorithm": "als", "status": "success"})
    tracker.finish()
    tracker.close()

    payload = json.loads(
        (tmp_path / "exp" / "experiment.json").read_text(encoding="utf-8")
    )
    assert payload["status"] == "success"
    assert payload["algorithms"][0]["algorithm"] == "als"
    assert payload["experiment_id"] == tracker.experiment_id
    assert "finished_at" in payload


def test_failed_experiment_is_recorded(config, tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp")
    tracker.start(config, mode="full", parameters={})

    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        tracker.fail(exc)
    tracker.close()

    payload = json.loads(
        (tmp_path / "exp" / "experiment.json").read_text(encoding="utf-8")
    )
    assert payload["status"] == "failed"
    assert payload["error_type"] == "RuntimeError"
    assert payload["error_message"] == "boom"


def test_tracker_logs_experiment_events(config, tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp")
    tracker.start(config, mode="full", parameters={})
    tracker.event("model_fit_start", algorithm="als")
    tracker.event("model_fit_success", algorithm="als")
    tracker.event("recall_start")
    tracker.event("recall_success")
    tracker.event("evaluation_start")
    tracker.event("evaluation_success")
    tracker.finish()
    tracker.close()

    log_text = (tmp_path / "exp" / "run.log").read_text(encoding="utf-8")
    for event in (
        "experiment_start",
        "model_fit_start",
        "model_fit_success",
        "recall_start",
        "recall_success",
        "evaluation_start",
        "evaluation_success",
        "experiment_finish",
    ):
        assert event in log_text


def test_tracker_rejects_unknown_event(tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp")

    with pytest.raises(ValueError, match="Unknown experiment event"):
        tracker.event("not_an_event")
    tracker.close()


def test_tracker_stage_timings(config, tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp")
    tracker.start(config, mode="full", parameters={})
    tracker.mark_stage("model_fit")
    tracker.complete_stage("model_fit", 123.45)
    tracker.finish()
    tracker.close()

    payload = json.loads(
        (tmp_path / "exp" / "experiment.json").read_text(encoding="utf-8")
    )
    assert payload["stages"]["model_fit"]["duration_ms"] == pytest.approx(123.45)


def test_dataset_versions_fallback(tmp_path: Path) -> None:
    from src.utils.config import Config

    config = Config(
        {
            "paths": {
                "results_dir": str(tmp_path / "missing-results"),
                "split_dir": str(tmp_path / "missing-split"),
            }
        },
        root=tmp_path,
    )

    versions = dataset_versions(config)

    assert versions["dataset_version"] == "movielens-1m@unknown"
    assert versions["split_version"].startswith("user-temporal")


def test_validate_batch4_config_accepts_current(config) -> None:
    validate_batch4_config(config)


@pytest.mark.parametrize(
    "section, key, value, match",
    [
        ("recommendation", ("als", "factors"), 0, "factors"),
        ("recommendation", ("als", "iterations"), 0, "iterations"),
        ("recommendation", ("als", "regularization"), -0.1, "regularization"),
        ("recommendation", ("als", "alpha"), 0, "alpha"),
        (
            "recommendation",
            ("fusion", "per_source_candidates"),
            0,
            "per_source_candidates",
        ),
        ("recommendation", ("fusion", "sources"), ["popular"], "sources"),
        ("recommendation", ("fusion", "rrf", "c"), -1, "c"),
        ("evaluation", "recall_k_list", [0], "recall_k_list"),
        ("evaluation", "min_validation_positives", 0, "min_validation_positives"),
    ],
)
def test_validate_batch4_config_rejects_invalid_values(
    config, section: str, key: str, value, match: str
) -> None:
    mutated = _mutated_config(config, section, key, value)

    with pytest.raises(Exception, match=match):
        validate_batch4_config(mutated)


def test_validate_batch4_config_rejects_invalid_weights(config) -> None:
    mutated = _mutated_config(
        config,
        "recommendation",
        ("fusion", "weighted", "weights"),
        {"popular": -1.0, "item_cf": 0, "user_cf": 0, "als": 0},
    )

    with pytest.raises(Exception, match="weights"):
        validate_batch4_config(mutated)


def test_experiment_record_links_parameters_and_results(config, tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp")
    tracker.start(config, mode="full", parameters={"als": {"factors": 64}})
    tracker.add_algorithm_record(
        {"algorithm": "als", "parameters_ref": "parameters.als", "status": "success"}
    )
    tracker.finish()
    tracker.close()

    payload = json.loads(
        (tmp_path / "exp" / "experiment.json").read_text(encoding="utf-8")
    )
    assert payload["parameters"]["als"]["factors"] == 64
    assert payload["algorithms"][0]["parameters_ref"] == "parameters.als"


def test_tracker_file_handler_does_not_leak(config, tmp_path: Path) -> None:
    logger_name = "batch4.experiment.test_leak"
    logger = logging.getLogger(logger_name)
    tracker = ExperimentTracker(tmp_path / "exp", logger_name=logger_name)
    tracker.start(config, mode="full", parameters={})
    tracker.finish()
    tracker.close()

    handlers = [
        handler
        for handler in logger.handlers
        if isinstance(handler, logging.FileHandler)
    ]
    assert handlers == []

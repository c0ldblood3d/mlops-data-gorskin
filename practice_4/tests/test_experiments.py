"""Checks for data integrity, split isolation and actual MLflow run structure."""
import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

from practice_4.run_experiments import (
    CONFIGS, ROOT, check_run, get_split, load_wine, make_model, sha256,
)


def test_hash_mismatch_fails_before_csv_read(tmp_path):
    path = tmp_path / "wine.csv"
    path.write_text("corrupted file")
    with pytest.raises(ValueError, match="SHA-256 Wine не совпал"):
        load_wine("test-dataset", "0" * 64, path)


def test_hash_must_be_valid(tmp_path):
    with pytest.raises(ValueError, match="64"):
        load_wine("test-dataset", "wrong-hash", tmp_path / "wine.csv")


def test_split_is_persisted_disjoint_and_stratified(tmp_path):
    frame = pd.DataFrame({"feature": range(180), "target": [0, 1, 2] * 60})
    path = tmp_path / "splits.json"
    first = get_split(frame, "sample-hash", 42, path)
    before = path.read_bytes()
    assert get_split(frame, "sample-hash", 42, path) == first
    assert before == path.read_bytes()
    indices = first["indices"]
    assert [len(indices[k]) for k in ("train", "validation", "test")] == [108, 36, 36]
    assert len(set(sum(indices.values(), []))) == len(frame)
    for rows in indices.values():
        assert frame.target.iloc[rows].value_counts().nunique() == 1
    with pytest.raises(ValueError, match="split не совпал"):
        get_split(frame, "changed-hash", 42, path)
    with pytest.raises(ValueError, match="split не совпал"):
        get_split(frame, "sample-hash", 17, path)
    damaged = json.loads(path.read_text())
    damaged["indices"]["test"][0] = damaged["indices"]["train"][0]
    path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="split не совпал"):
        get_split(frame, "sample-hash", 42, path)


def test_scaling_is_inside_unfitted_pipeline():
    for _, family, params in CONFIGS:
        model = make_model(family, params, 42)
        assert not hasattr(model.named_steps["classifier"], "classes_")
        if family == "logistic_regression":
            assert "scaler" in model.named_steps
            assert not hasattr(model.named_steps["scaler"], "mean_")


def test_incomplete_run_is_rejected(tmp_path):
    previous_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'test.db'}")
        experiment_id = mlflow.create_experiment("incomplete-run-test")
        client = MlflowClient()
        run = client.create_run(experiment_id)
        # No model artifact, no metrics: verification must fail closed.
        with pytest.raises(Exception):
            check_run(client, run.info.run_id, "logistic_regression", {}, "split")
    finally:
        mlflow.set_tracking_uri(previous_uri)


def test_completed_runs_and_model_artifacts():
    """Uses the real saved batch, not a mock of the logging implementation."""
    results = ROOT / "practice_4/results.json"
    if not results.exists():
        pytest.skip("Run run_experiments.py first for the integration check")
    summary = json.loads(results.read_text())
    if summary["tracking_uri"].startswith("sqlite:///"):
        database = Path(summary["tracking_uri"][len("sqlite:///"):])
        if not database.is_file():
            pytest.skip("The recorded MLflow database is not present on this machine; run experiments first")
    previous_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(summary["tracking_uri"])
        client = MlflowClient()
        runs = mlflow.search_runs(
            experiment_ids=[summary["experiment_id"]],
            filter_string=f"tags.batch_id = '{summary['batch_id']}'",
        )
        assert len(runs) == 6
        assert runs["tags.model_family"].value_counts().to_dict() == {
            "logistic_regression": 3, "random_forest": 3,
        }
        for _, row in runs.iterrows():
            run = client.get_run(row.run_id)
            assert run.info.status == "FINISHED"
            checks = check_run(client, row.run_id, row["tags.model_family"], summary["provenance"], summary["split_sha256"])
            assert all(checks.values())
            assert any(k.startswith("test_") for k in run.data.metrics) == (row.run_id == summary["best_run_id"])
            manifest = client.download_artifacts(row.run_id, "splits.json")
            assert sha256(Path(manifest)) == summary["split_sha256"]
        artifact = client.download_artifacts(summary["best_run_id"], "verification.json")
        verification = json.loads(Path(artifact).read_text())
        assert verification["all_passed"] and all(verification["checks"].values())
    finally:
        mlflow.set_tracking_uri(previous_uri)

"""Validate the existing experiment results and update the shared report."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np

from practice_4.run_experiments import ROOT, METRICS, sha256, update_report, write_json


def checked(command: list[str]) -> str:
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stdout}\n{result.stderr}")
    print(result.stdout.strip())
    return result.stdout.strip()


def validate(require_published: bool = False) -> dict:
    summary = json.loads((ROOT / "practice_4/results.json").read_text())
    verification = json.loads((ROOT / "verification.json").read_text())
    if verification["best_run_id"] != summary["best_run_id"] or not verification["all_passed"]:
        raise ValueError("verification.json не соответствует проверяемой серии")
    if require_published and (summary["clearml"]["status"] != "published" or summary["provenance"]["dataset_source"] != "clearml_dataset"):
        raise ValueError("Полный запуск с публикацией ClearML ещё не выполнен")
    checked([sys.executable, "-m", "pip", "check"])
    checked(["poetry", "check", "--lock"])
    test_output = checked([sys.executable, "-m", "pytest", "-q"])
    mlflow.set_tracking_uri(summary["tracking_uri"])
    runs = mlflow.search_runs(experiment_ids=[summary["experiment_id"]], filter_string="attributes.status = 'FINISHED'", max_results=10000)
    same_split = runs[runs["tags.split_sha256"] == summary["split_sha256"]]
    batches = [group for _, group in same_split.groupby("tags.batch_id") if len(group) == 6]
    reproducibility = "one_batch_only"
    if len(batches) >= 2:
        reference = batches[0].sort_values("params.config_index")
        for batch in batches[1:]:
            batch = batch.sort_values("params.config_index")
            if not np.allclose(reference[[f"metrics.{k}" for k in METRICS]].to_numpy(dtype=float), batch[[f"metrics.{k}" for k in METRICS]].to_numpy(dtype=float), rtol=0, atol=1e-12):
                raise ValueError("Validation-метрики серий с одинаковым split не совпали")
        reproducibility = f"passed: {len(batches)} batches, {len(batches) * 6} runs, one experiment, identical split and validation metrics"
    data_status = "not_present; restore with dvc pull to check practice 3"
    expected = {
        "iris.csv": "3e1ba63f55da2aabc432d00b1670140f5162bf9ef34b837598ec2fc176c9ff26",
        "wine.csv": summary["provenance"]["dataset_sha256"],
    }
    if all((ROOT / "data" / name).is_file() for name in expected):
        for name, digest in expected.items():
            if sha256(ROOT / "data" / name) != digest:
                raise ValueError(f"Восстановленный DVC файл {name} не совпал с практикой 3")
        checked([sys.executable, "check_data.py"])
        data_status = "passed: Iris and Wine SHA-256 match practice 3"
    status = {
        "best_run_id": summary["best_run_id"], "pip_check": "passed", "poetry_lock": "passed",
        "pytest": test_output.splitlines()[-1], "reproducibility": reproducibility,
        "dvc_data": data_status, "clearml": summary["clearml"]["status"],
    }
    write_json(ROOT / "practice_4/validation.json", status)
    update_report(summary)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-published", action="store_true")
    args = parser.parse_args()
    try:
        validate(args.require_published)
    except Exception as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Wine: verified ClearML data -> six MLflow runs -> checked ClearML model.

Run from the repository root with ``poetry run python run_experiments.py --help``.
Test data are used only after validation-based selection, never in the search.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import socket
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "practice_4/runtime/matplotlib"))

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted")
CONFIGS = (
    ("lr-c001", "logistic_regression", dict(C=0.01, solver="lbfgs", max_iter=3000)),
    ("lr-c1", "logistic_regression", dict(C=1.0, solver="lbfgs", max_iter=3000)),
    ("lr-c10", "logistic_regression", dict(C=10.0, solver="lbfgs", max_iter=3000)),
    ("rf-shallow", "random_forest", dict(n_estimators=100, max_depth=3, min_samples_leaf=3, max_features="sqrt")),
    ("rf-medium", "random_forest", dict(n_estimators=200, max_depth=6, min_samples_leaf=2, max_features="sqrt")),
    ("rf-full", "random_forest", dict(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features=1.0)),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def versions() -> dict:
    return {"Python": platform.python_version(), **{
        ("mlflow" if name == "mlflow-skinny" else name): importlib.metadata.version(name)
        for name in ("mlflow-skinny", "clearml", "scikit-learn", "pandas", "dvc", "numpy", "matplotlib", "joblib")
    }}


def check_network(url: str) -> None:
    """Fail promptly on unavailable DNS rather than enter SDK retry loops."""
    host = urlparse(url).hostname
    if host:
        try:
            socket.getaddrinfo(host, None)
        except OSError as exc:
            raise RuntimeError(f"Сервер {host} недоступен: не удалось разрешить DNS") from exc


def check_clearml_network() -> None:
    from clearml.backend_api import Session
    check_network(Session.get_api_server_host())


def load_wine(dataset_id: str, expected_sha: str, local_wine: Path | None = None):
    """No sklearn generator or silent local fallback is allowed here."""
    expected_sha = expected_sha.lower()
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha):
        raise ValueError("Ожидаемый SHA-256 должен содержать 64 шестнадцатеричных символа")
    if local_wine is None:
        from clearml import Dataset
        check_clearml_network()
        dataset = Dataset.get(dataset_id=dataset_id)
        if not dataset.is_final():
            raise ValueError("ClearML Dataset не финализирован")
        path = Path(dataset.get_local_copy()) / "wine.csv"
        source = "clearml_dataset"
    else:
        path = local_wine.resolve()
        source = "local_verified_copy"
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует Wine: {path}")
    actual = sha256(path)
    if actual != expected_sha:
        raise ValueError(f"SHA-256 Wine не совпал: ожидался {expected_sha}, получен {actual}")
    frame = pd.read_csv(path)
    if frame.shape != (178, 14) or "target" not in frame or frame.isna().any().any():
        raise ValueError("Ожидается Wine без пропусков: 178 строк, 13 признаков и target")
    if any(str(c).startswith("Unnamed") for c in frame):
        raise ValueError("В CSV появился индекс")
    if not frame.select_dtypes(include="number").columns.equals(frame.columns):
        raise ValueError("Все столбцы Wine должны быть числовыми")
    if set(frame.target.unique()) != {0, 1, 2}:
        raise ValueError("Ожидались классы target 0, 1, 2")
    return frame, {"dataset_id": dataset_id, "dataset_sha256": actual, "dataset_source": source}


def get_split(frame: pd.DataFrame, dataset_sha: str, seed: int, path: Path) -> dict:
    """Persist row positions; reject a modified or foreign split on subsequent runs."""
    indices = np.arange(len(frame))
    train, remaining = train_test_split(indices, test_size=0.4, stratify=frame.target, random_state=seed)
    validation, test = train_test_split(remaining, test_size=0.5, stratify=frame.target.iloc[remaining], random_state=seed)
    expected = {
        "dataset_sha256": dataset_sha, "random_state": seed,
        "method": "stratified 60/20/20; train_test_split(test_size=0.4), then 0.5",
        "feature_columns": list(frame.drop(columns="target").columns),
        "indices": {"train": train.tolist(), "validation": validation.tolist(), "test": test.tolist()},
    }
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Сохранённый split не совпал: {path}; используйте отдельную директорию для другого seed/dataset")
    else:
        write_json(path, expected)
    return expected


def make_model(family: str, params: dict, seed: int):
    if family == "logistic_regression":
        return Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(**params, random_state=seed))])
    if family == "random_forest":
        return Pipeline([("classifier", RandomForestClassifier(**params, random_state=seed, n_jobs=1))])
    raise ValueError(f"Неизвестная модель: {family}")


def scores(y, prediction) -> dict:
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "precision_weighted": float(precision_score(y, prediction, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y, prediction, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y, prediction, average="weighted", zero_division=0)),
    }


def check_run(client: MlflowClient, run_id: str, family: str, provenance: dict, split_hash: str) -> dict:
    run = client.get_run(run_id)
    required = {"model_type", "random_state", "config_index"}
    required |= {"C", "solver", "max_iter"} if family == "logistic_regression" else {"n_estimators", "max_depth", "min_samples_leaf", "max_features", "n_jobs"}
    checks = {
        "params_complete": required <= run.data.params.keys(),
        "metrics_complete": set(METRICS) | {"training_time"} <= run.data.metrics.keys(),
        "metrics_finite": all(np.isfinite(run.data.metrics.get(k, np.nan)) for k in (*METRICS, "training_time")),
        "dataset_tags_match": all(run.data.tags.get(k) == v for k, v in provenance.items()),
        "model_family_tag": run.data.tags.get("model_family") == family,
        "split_tag_matches": run.data.tags.get("split_sha256") == split_hash,
    }
    info = mlflow.models.get_model_info(f"runs:/{run_id}/model")
    checks["signature_present"] = info.signature is not None
    checks["input_example_present"] = bool(info.saved_input_example_info)
    if not all(checks.values()):
        raise RuntimeError(f"Неполное логирование run {run_id}: {checks}")
    return checks


def evaluate_artifacts(y, prediction, output: Path, prefix: str) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    report = classification_report(y, prediction, labels=[0, 1, 2], output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, prediction, labels=[0, 1, 2])
    report_path, matrix_path = output / f"{prefix}_per_class.json", output / f"{prefix}_confusion_matrix.json"
    write_json(report_path, report)
    write_json(matrix_path, {"labels": [0, 1, 2], "matrix": matrix.tolist()})
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center")
    ax.set(xticks=[0, 1, 2], yticks=[0, 1, 2], xlabel="Predicted class", ylabel="True class", title=f"Wine — {prefix}")
    fig.tight_layout()
    image_path = output / f"{prefix}_confusion_matrix.png"
    fig.savefig(image_path, dpi=150)
    plt.close(fig)
    return [report_path, matrix_path, image_path]


def register_clearml(summary: dict, model_path: Path, output: Path) -> dict:
    from clearml import OutputModel, Task
    # A local test cannot certify that Dataset.get() retrieved the finalized version.
    if summary["provenance"]["dataset_source"] != "clearml_dataset":
        raise ValueError("Для сдачи запустите без --local-wine: требуется получение Dataset по ID")
    check_clearml_network()
    task = Task.init(
        project_name="MIIT/MLOps/practice_4/gorskin", task_name="wine-best-model",
        task_type=Task.TaskTypes.training, reuse_last_task_id=False, output_uri=True,
        auto_connect_frameworks=False, auto_connect_arg_parser=False,
        auto_resource_monitoring=False,
    )
    try:
        task.connect({**summary["best_params"], "mlflow_run_id": summary["best_run_id"],
                      "mlflow_tracking_uri": summary["tracking_uri"], **summary["provenance"]}, name="best_configuration")
        task.set_tags(["practice_4", "wine", summary["best_family"]])
        logger = task.get_logger()
        for split in ("validation", "test"):
            for name, value in summary[f"{split}_metrics"].items():
                logger.report_scalar(title=split, series=name, value=value, iteration=0)
        table = pd.read_csv(output / "comparison.csv")
        logger.report_table(title="Model comparison", series="validation", table_plot=table, iteration=0)
        for name in ("verification.json", "comparison.csv", "splits.json", "summary.json", "test_per_class.json", "test_confusion_matrix.png"):
            if not task.upload_artifact(name=name, artifact_object=str(output / name), wait_on_upload=True):
                raise RuntimeError(f"Не удалось загрузить artifact {name} в ClearML")
        registered = OutputModel(task=task, name="wine-best-model", framework="ScikitLearn", label_enumeration={"class_0": 0, "class_1": 1, "class_2": 2})
        for key, value in {"mlflow_run_id": summary["best_run_id"], "clearml_dataset_id": summary["provenance"]["dataset_id"], "dataset_sha256": summary["provenance"]["dataset_sha256"]}.items():
            registered.set_metadata(key=key, value=value, v_type="str")
        registered.update_weights(weights_filename=str(model_path), auto_delete_file=False, async_enable=False)
        OutputModel.wait_for_uploads()
        if not registered.url:
            raise RuntimeError("ClearML OutputModel не содержит URL загруженной модели")
        registered.publish()
        if not registered.published:
            raise RuntimeError("ClearML OutputModel не опубликована")
        receipt = {"status": "published", "task_id": task.id, "model_id": registered.id, "task_url": task.get_output_log_web_page()}
        task.close()
        return receipt
    except Exception:
        task.mark_failed(status_reason="Practice 4: registration or artifact verification failed")
        task.close()
        raise


def update_report(summary: dict) -> None:
    """Replace only our section; retain the complete practice 3 report."""
    path = ROOT / "REPORT.md"
    marker = "<!-- practice-4-results -->"
    previous = path.read_text().split(marker)[0].rstrip()
    local = summary["provenance"]["dataset_source"] != "clearml_dataset"
    lines = [marker, "## Эксперименты", "",
             "Статус: **локальная проверка на сохранённой копии Wine; сервер ClearML не проверен**." if local else "Источник данных: финализированный ClearML Dataset, полученный по ID.", "",
             f"- Dataset ID: `{summary['provenance']['dataset_id']}`.",
             f"- WINE_SHA256: `{summary['provenance']['dataset_sha256']}`; проверен до обучения.",
             f"- MLflow tracking URI: `{summary['tracking_uri']}`.",
             f"- Experiment: `{summary['experiment_name']}`, ID `{summary['experiment_id']}`.",
             f"- Batch ID: `{summary['batch_id']}`. Сравниваются только runs этой серии.",
             f"- Лучший MLflow run ID: `{summary['best_run_id']}`.",
             f"- Split: train {summary['split_sizes']['train']}, validation {summary['split_sizes']['validation']}, test {summary['split_sizes']['test']}; 60/20/20 с округлением, стратификация, random_state={summary['random_state']}.",
             f"- Индексы строк: `practice_4/splits.json`; SHA-256 `{summary['split_sha256']}`.",
             "- StandardScaler обучается только на train и входит в Pipeline Logistic Regression. Random Forest использует исходные признаки.", "",
             "### Фактическое окружение", "", "| Компонент | Версия |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in summary["versions"].items()]
    lines += ["", "### Сравнение моделей", "", "| run ID | model family | основные параметры | validation F1 | training time, s |", "|---|---|---|---:|---:|"]
    for row in summary["comparison"]:
        lines.append(f"| `{row['run_id']}` | {row['model_family']} | `{row['params']}` | {row['f1_weighted']:.6f} | {row['training_time']:.6f} |")
    lines += ["", f"Выбрана **{summary['best_name']}** по максимальному validation F1. При равенстве используется заранее заданный порядок конфигураций (config_index), поэтому выбор не зависит от случайных колебаний времени обучения. Test не использовался при выборе.", "",
              "### Качество и время", ""]
    for family in ("logistic_regression", "random_forest"):
        rows = [r for r in summary["comparison"] if r["model_family"] == family]
        lines.append(f"- {family}: validation F1 {min(r['f1_weighted'] for r in rows):.4f}–{max(r['f1_weighted'] for r in rows):.4f}; обучение {min(r['training_time'] for r in rows):.4f}–{max(r['training_time'] for r in rows):.4f} с.")
    lines += ["", "На этой небольшой выборке сравниваем качество на validation, а измеренное время характеризует только текущую машину. Увеличение числа деревьев и глубины оправдано лишь при улучшении validation F1; по этим шести запускам нельзя делать вывод обо всех возможных конфигурациях.", "",
              "### Метрики выбранной модели", "", "| Метрика | Validation | Test |", "|---|---:|---:|"]
    lines += [f"| {key} | {summary['validation_metrics'][key]:.6f} | {summary['test_metrics'][key]:.6f} |" for key in METRICS]
    lines += ["", "Test оценён после выбора модели. Загруженная через `runs:/<run_id>/model` модель дала те же предсказания с исходными именами признаков. Signature, входной пример из пяти строк, параметры, метрики, теги и изоляция test автоматически проверены; результат — `verification.json` и artifact лучшего run.", "", "### ClearML", ""]
    clearml = summary["clearml"]
    if clearml["status"] == "published":
        lines += [f"- Task ID: `{clearml['task_id']}`.", f"- Model ID: `{clearml['model_id']}` (Published).", f"- [Открыть Task]({clearml['task_url']})."]
    else:
        lines += [f"Статус: `{clearml['status']}`. Task ID и Model ID не получены. Регистрация на сервере ещё не завершена; локальная проверка не заменяет этот пункт задания."]
    lines += ["", "### Повторение в чистом окружении", "", "```bash", "poetry sync", "poetry run python --version", "poetry run python -m pip check", "poetry run clearml-init", "poetry run python run_experiments.py \\", f"  --dataset-id {summary['provenance']['dataset_id']} \\", f"  --expected-sha256 {summary['provenance']['dataset_sha256']}", "```", "", "Команды MLflow server и проверок приведены в README. Повторный запуск создаёт шесть новых runs в том же experiment. Локальная SQLite-база и артефакты не включены в Git; их воссоздаёт эта команда.", ""]
    validation_file = ROOT / "practice_4/validation.json"
    if validation_file.exists():
        validation = json.loads(validation_file.read_text())
        lines += ["### Проверки выполнения", "",
                  f"- Проверка зависимостей pip check: `{validation.get('pip_check', 'not_run')}`.",
                  f"- Проверка Poetry lock: `{validation.get('poetry_lock', 'not_run')}`.",
                  f"- Автоматические тесты: `{validation.get('pytest', 'not_run')}`.",
                  f"- Проверка повторного запуска: `{validation.get('reproducibility', 'not_run')}`.",
                  f"- Проверка восстановленных DVC-данных: `{validation.get('dvc_data', 'not_run')}`.", ""]
        if clearml["status"] != "published":
            lines += ["Полный запуск и публикация в GitHub пока заблокированы отсутствием внешнего сетевого доступа в текущей среде. Для завершения из обычного терминала выполните `bash finish_practice.sh`: команда получит Dataset по ID, опубликует модель в ClearML, обновит идентификаторы в отчёте, выполнит проверки и отправит изменения в GitHub.", ""]
    path.write_text(previous + "\n\n" + "\n".join(lines))


def execute(args) -> dict:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame, provenance = load_wine(args.dataset_id, args.expected_sha256, args.local_wine)
    split = get_split(frame, provenance["dataset_sha256"], args.random_state, args.split_file)
    write_json(output / "splits.json", split)
    split_hash = sha256(output / "splits.json")
    X, y = frame.drop(columns="target"), frame.target
    train_i, val_i, test_i = (split["indices"][key] for key in ("train", "validation", "test"))
    X_train, X_val, y_train, y_val = X.iloc[train_i], X.iloc[val_i], y.iloc[train_i], y.iloc[val_i]
    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.set_experiment(args.experiment_name)
    client = MlflowClient()
    batch = uuid.uuid4().hex
    fitted, run_ids = {}, []
    for index, (name, family, params) in enumerate(CONFIGS):
        model = make_model(family, params, args.random_state)
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=name, tags={
            "model_family": family, "batch_id": batch, "split_sha256": split_hash, **provenance,
        }) as active:
            rid = active.info.run_id
            start = time.perf_counter()
            model.fit(X_train, y_train)
            training_time = time.perf_counter() - start
            mlflow.log_params({"model_type": family, "random_state": args.random_state, "config_index": index, **params,
                               **({"n_jobs": 1} if family == "random_forest" else {})})
            mlflow.log_metrics({**scores(y_val, model.predict(X_val)), "training_time": training_time})
            mlflow.log_artifact(str(output / "splits.json"))
            example = X_train.head(5)
            mlflow.sklearn.log_model(model, name="model", signature=infer_signature(example, model.predict(example)),
                                    input_example=example, pip_requirements=[
                                        f"scikit-learn=={importlib.metadata.version('scikit-learn')}",
                                        f"pandas=={importlib.metadata.version('pandas')}",
                                        f"numpy=={importlib.metadata.version('numpy')}",
                                        f"cloudpickle=={importlib.metadata.version('cloudpickle')}",
                                    ])
            check_run(client, rid, family, provenance, split_hash)
        fitted[rid] = model
        run_ids.append(rid)
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], filter_string=f"tags.batch_id = '{batch}'", max_results=100)
    if len(runs) != len(CONFIGS) or set(runs.run_id) != set(run_ids) or not (runs.status == "FINISHED").all():
        raise RuntimeError("Ожидалось шесть завершённых MLflow runs текущей серии")
    runs["config_order"] = runs["params.config_index"].astype(int)
    runs = runs.sort_values(["metrics.f1_weighted", "config_order"], ascending=[False, True])
    best = runs.iloc[0]
    best_id = best.run_id
    best_model = fitted[best_id]
    # Test is first accessed here, after the winner has been selected.
    X_test, y_test = X.iloc[test_i], y.iloc[test_i]
    prediction = best_model.predict(X_test)
    test_metrics = scores(y_test, prediction)
    loaded = mlflow.sklearn.load_model(f"runs:/{best_id}/model")
    loaded_prediction = loaded.predict(X_test)
    info = mlflow.models.get_model_info(f"runs:/{best_id}/model")
    comparison = []
    for _, row in runs.iterrows():
        params = client.get_run(row.run_id).data.params
        comparison.append({"run_id": row.run_id, "run_name": row["tags.mlflow.runName"],
                           "model_family": row["tags.model_family"],
                           "params": json.dumps(params, sort_keys=True),
                           **{key: float(row[f"metrics.{key}"]) for key in METRICS},
                           "training_time": float(row["metrics.training_time"])})
    pd.DataFrame(comparison).to_csv(output / "comparison.csv", index=False)
    verification = {
        "best_run_id": best_id, "model_uri": f"runs:/{best_id}/model", **provenance,
        "split_sha256": split_hash, "run_ids": run_ids,
        "checks": {
            "predictions_equal": bool(np.array_equal(prediction, loaded_prediction)),
            "original_feature_names": list(loaded.feature_names_in_) == list(X_test.columns),
            "signature_present": info.signature is not None,
            "signature_columns": info.signature is not None and info.signature.inputs.input_names() == list(X.columns),
            "input_example_five_rows": len(mlflow.models.Model.load(f"runs:/{best_id}/model").load_input_example(f"runs:/{best_id}/model")) == 5,
            "six_finished_runs": len(runs) == 6,
            "split_disjoint": not (set(train_i) & set(val_i) or set(train_i) & set(test_i) or set(val_i) & set(test_i)),
            "split_covers_dataset": set(train_i + val_i + test_i) == set(range(len(frame))),
        },
        "runs": {row["run_id"]: check_run(client, row["run_id"], row["model_family"], provenance, split_hash) for row in comparison},
    }
    if not all(verification["checks"].values()):
        raise RuntimeError(f"Проверка модели не пройдена: {verification['checks']}")
    model_path = output / "best_model.joblib"
    joblib.dump(loaded, model_path)
    if not np.array_equal(joblib.load(model_path).predict(X_test), prediction):
        raise RuntimeError("Файл модели для ClearML не прошёл проверку загрузки")
    with mlflow.start_run(run_id=best_id):
        mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})
        for file in evaluate_artifacts(y_test, prediction, output, "test"):
            mlflow.log_artifact(str(file))
        mlflow.log_artifact(str(output / "comparison.csv"))
    for rid in run_ids:
        metrics = client.get_run(rid).data.metrics
        if (rid == best_id and not {f"test_{k}" for k in METRICS} <= metrics.keys()) or (rid != best_id and any(k.startswith("test_") for k in metrics)):
            raise RuntimeError("Test-метрики должны присутствовать только у выбранного run")
    verification["checks"]["test_only_in_best_run"] = True
    verification["checks"]["clearml_model_file_loads"] = True
    verification["all_passed"] = True
    write_json(output / "verification.json", verification)
    write_json(ROOT / "verification.json", verification)
    with mlflow.start_run(run_id=best_id):
        mlflow.log_artifact(str(output / "verification.json"))
    best_row = comparison[0]
    summary = {
        "experiment_id": experiment.experiment_id, "tracking_uri": args.tracking_uri,
        "experiment_name": args.experiment_name, "batch_id": batch, "best_run_id": best_id,
        "best_name": best_row["run_name"], "best_family": best_row["model_family"],
        "best_params": client.get_run(best_id).data.params,
        "validation_metrics": {key: best_row[key] for key in METRICS}, "test_metrics": test_metrics,
        "provenance": provenance, "random_state": args.random_state, "split_sha256": split_hash,
        "split_sizes": {key: len(value) for key, value in split["indices"].items()},
        "comparison": comparison, "versions": versions(),
        "clearml": {"status": "skipped" if args.skip_clearml else "pending"},
    }
    write_json(output / "summary.json", summary)
    update_report(summary)
    if not args.skip_clearml:
        try:
            summary["clearml"] = register_clearml(summary, model_path, output)
        except Exception:
            summary["clearml"] = {"status": "failed"}
            write_json(output / "summary.json", summary)
            write_json(ROOT / "practice_4/results.json", summary)
            update_report(summary)
            raise
    write_json(output / "summary.json", summary)
    write_json(ROOT / "practice_4/results.json", summary)
    update_report(summary)
    print(f"Experiment ID: {summary['experiment_id']}\nBest run ID: {best_id}\nTest F1: {test_metrics['f1_weighted']:.6f}")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--experiment-name", default="miit-mlops-practice-4-gorskin")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--split-file", type=Path, default=ROOT / "practice_4/splits.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "practice_4/outputs")
    parser.add_argument("--skip-clearml", action="store_true", help="Выполнить MLflow без создания Task/OutputModel")
    parser.add_argument("--local-wine", type=Path, help="Только локальная проверка на существующей копии; не заменяет Dataset.get при сдаче")
    args = parser.parse_args(argv)
    if args.local_wine and not args.skip_clearml:
        parser.error("--local-wine разрешён только вместе с --skip-clearml")
    return args


def main(argv=None) -> int:
    try:
        execute(parse_args(argv))
        return 0
    except Exception as exc:
        print(f"Ошибка ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

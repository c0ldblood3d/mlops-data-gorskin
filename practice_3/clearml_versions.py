from __future__ import annotations
import subprocess
import sys
from pathlib import Path

from clearml import Dataset

STUDENT = "gorskin"
PROJECT = f"MIIT/MLOps/practice_3/{STUDENT}"
NAME = f"sklearn-tabular-{STUDENT}"
DATA = Path(__file__).resolve().parents[1] / "data"


def prep(mode: str) -> None:
    subprocess.run([sys.executable, str(Path(__file__).with_name("prepare_data.py")), mode], check=True)


def main() -> None:
    prep("base")
    base = Dataset.create(
        dataset_project=PROJECT,
        dataset_name=NAME,
        dataset_version="1.0.0",
        dataset_tags=["base"],
        description="Base version: исходный Iris (load_iris)",
    )
    base.add_files(str(DATA / "iris.csv"))
    base.upload()
    base.finalize()
    BASE_ID = base.id
    print("BASE_ID =", BASE_ID)

    prep("wine")
    wine = Dataset.create(
        dataset_project=PROJECT,
        dataset_name=NAME,
        dataset_version="1.1.0",
        parent_datasets=[BASE_ID],
        dataset_tags=["wine"],
        description="Child of 1.0.0: добавлен Wine (load_wine)",
    )
    wine.add_files(str(DATA / "wine.csv"))
    wine.upload()
    wine.finalize()
    WINE_ID = wine.id
    print("WINE_ID =", WINE_ID)



    prep("iris_features")
    feat = Dataset.create(
        dataset_project=PROJECT,
        dataset_name=NAME,
        dataset_version="2.0.0",
        parent_datasets=[BASE_ID],
        dataset_tags=["iris_features"],
        description="Ветвь от 1.0.0: Iris + sepal_area и petal_area",
    )
    feat.add_files(str(DATA / "iris.csv"))
    feat.upload()
    feat.finalize()
    IRIS_FEATURES_ID = feat.id
    print("IRIS_FEATURES_ID =", IRIS_FEATURES_ID)


if __name__ == "__main__":
    main()

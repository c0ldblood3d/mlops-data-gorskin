# MLOps — практики 3 и 4

Один репозиторий, общий `REPORT.md`, окружение и история DVC.

| Путь | Содержание |
|---|---|
| `practice_3/` | Подготовка и проверка данных, создание ClearML Dataset versions |
| `practice_4/` | Сравнение моделей, тесты, сохранённый split, сводка фактического запуска |
| `data.dvc`, `.dvc/` | Исходные метаданные DVC из практики 3 |
| `data/` | CSV под управлением DVC; в Git не включаются |
| `prepare_data.py`, `check_data.py` | Совместимые команды практики 3 из корня |
| `run_experiments.py` | Вход в практику 4 из корня |
| `verification.json` | Проверка лучшей модели последней выполненной серии |

Все команды выполняются **из корня этого репозитория**.

## Установка

Нужны Python 3.12 и Poetry 2.x.

```bash
git clone https://github.com/c0ldblood3d/mlops-data-gorskin.git
cd mlops-data-gorskin
poetry env use python3.12
poetry sync
poetry run python --version
poetry run python -m pip check
```

В `poetry.lock` зафиксированы зависимости обеих работ. Используется MLflow 3.10.1
из официальных дистрибутивов `mlflow-skinny` и `mlflow-tracing`, дополненных
SQLite и компонентами Tracking Server. Это позволяет сохранить совместимость
с SSH-зависимостями DVC: полный дистрибутив `mlflow==3.10.1` требует
`cryptography<47`, а установленный SSH backend DVC — `cryptography>=48.0.1`.
Для MLflow используется pandas 2.3.3; исторические версии окружения практики 3
остались в соответствующем разделе отчёта. Wine не генерируется заново.

## Данные практики 3

На исходном Mac локальный DVC remote уже настроен. На другой машине сначала
нужно получить копию **содержимого remote** у автора и указать её локально:

```bash
poetry run dvc remote modify --local storage url /absolute/path/to/copied-dvc-remote
poetry run dvc pull
poetry run python check_data.py
```

Публичный GitHub содержит метаданные, а локальная директория remote на Mac
не доступна через GitHub. Для практики 4 DVC remote не требуется: Wine
скачивается непосредственно из ClearML по Dataset ID.

Скрипты практики 3 перемещены в `practice_3/`; корневые команды продолжают
работать. `practice_3/clearml_versions.py` **создаёт новые Dataset versions**,
поэтому для практики 4 его повторно запускать не нужно.

## Практика 4 — полный запуск

Для завершения уже подготовленной работы на этом Mac выполните из обычного
терминала с сетевым доступом:

```bash
bash finish_practice.sh
```

Команда выполняет полный запуск с ClearML, проверки, сохраняет реальные Task ID
и Model ID в отчёт, создаёт Git-коммит с результатами и отправляет `main` в
исходный репозиторий. При любой ошибке останавливается с ненулевым кодом.
Если нужен запуск без Git commit/push, используйте команду Python ниже.

Настройте свой доступ к тому же ClearML server. Ключи остаются в локальном
`~/clearml.conf` или переменных окружения; их нельзя добавлять в Git.

```bash
poetry run clearml-init
poetry run python run_experiments.py \
  --dataset-id 86cee555f29c49029010359490ab86be \
  --expected-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60
```

По умолчанию используется локальная SQLite-база `mlflow.db`. Скрипт:

1. Получает финализированный ClearML Dataset по ID и сверяет SHA-256 Wine.
2. Использует сохранённый стратифицированный split: 106 / 36 / 36 строк
   (60/20/20 с округлением), `random_state=42`.
3. Создаёт шесть новых runs в `miit-mlops-practice-4-gorskin`:
   три Logistic Regression со StandardScaler и три Random Forest.
4. Выбирает максимум validation F1; при равенстве — меньший config_index.
   После выбора один раз оценивает test. Загружает модель по
   `runs:/<run_id>/model` и сверяет предсказания.
5. Проверяет параметры, метрики, signature и input example всех runs,
   сохраняет `verification.json`, матрицу ошибок и метрики по классам.
6. Создаёт ClearML Task `MIIT/MLOps/practice_4/gorskin / wine-best-model`,
   загружает таблицу, модель и проверки; публикует OutputModel с metadata.
7. Обновляет только раздел `Эксперименты` в `REPORT.md` и `practice_4/results.json`.

Индексы split закреплены в `practice_4/splits.json`. Несовпадение данных,
seed или содержимого сохранённого split приводит к ошибке. Для отдельного
исследования другого seed передайте другой `--split-file` и `--output-dir`.
Повторный запуск создаёт новые runs в том же experiment. Таблица сравнения
включает только шесть runs текущей серии (`batch_id`), а не старые эксперименты.

Артефакты и полные результаты доступны в MLflow и в локальной директории
`practice_4/outputs/`, которая не добавляется в Git. При недоступном ClearML
или неполном логировании программа возвращает ненулевой код; ранее
записанные MLflow runs остаются доступны.

## Отдельный Tracking Server и интерфейс

API для базы, созданной запуском по умолчанию:

```bash
poetry run mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri "sqlite:///$PWD/mlflow.db"
```

Клиент подключается к <http://127.0.0.1:5000>. `mlflow-skinny` содержит API
сервера; готовый веб-интерфейс поставляется в полном дистрибутиве MLflow.
Серверный режим с **отдельным backend store** и хранилищем artifacts:

```bash
poetry run mlflow server --host 127.0.0.1 --port 5001 \
  --backend-store-uri "sqlite:///$PWD/mlflow-server.db" \
  --artifacts-destination "$PWD/mlartifacts-server"
```

Затем запустите ту же команду экспериментов, добавив
`--tracking-uri http://127.0.0.1:5001`, либо задайте `MLFLOW_TRACKING_URI`.
Сервер создаст собственный experiment в своей базе. Полный путь к локальной
базе в отчёте относится к машине, где выполнен запуск; на другой машине
он формируется автоматически.

Для полного веб-интерфейса установите MLflow отдельно от DVC:

```bash
python3.12 -m venv .mlflow-ui
.mlflow-ui/bin/python -m pip install mlflow==3.10.1
.mlflow-ui/bin/mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri "sqlite:///$PWD/mlflow.db"
```

Откройте <http://127.0.0.1:5000>. На порту 5000 должен работать один сервер:
сначала остановите ранее запущенный API-сервер, если использовали его.

## Проверки

```bash
poetry run python -m pip check
poetry run pytest -q
```

Интеграционный тест проверяет шесть реальных runs последней серии, их модели,
signature, общий split, теги и отсутствие test-метрик у остальных пяти runs.
На чистом clone без локальной базы этот тест пропускается до выполнения
экспериментов; остальные проверки не требуют ClearML.

## Локальная диагностика без сервера ClearML

Только для проверки кода на **уже скачанном** файле Wine:

```bash
poetry run python run_experiments.py \
  --dataset-id 86cee555f29c49029010359490ab86be \
  --expected-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60 \
  --local-wine /absolute/path/to/existing/wine.csv --skip-clearml
```

Этот режим явно записывает источник `local_verified_copy` и статус ClearML
`skipped`. Он не регистрирует модель и **не заменяет полный запуск для сдачи**.
Текущий фактический статус, метрики и идентификаторы смотрите в `REPORT.md`.

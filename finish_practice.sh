#!/usr/bin/env bash
# Run in an ordinary terminal with network access and existing ClearML credentials.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$repo_root"

poetry run python run_experiments.py \
  --dataset-id 86cee555f29c49029010359490ab86be \
  --expected-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60
poetry run python -m practice_4.validate_project --require-published

result_paths=(REPORT.md verification.json practice_4/results.json practice_4/validation.json practice_4/splits.json)
git add -- "${result_paths[@]}"
if ! git diff --cached --quiet -- "${result_paths[@]}"; then
  git commit -m "Record published ClearML model and verified practice 4 results" -- "${result_paths[@]}"
fi
git push origin HEAD:main
printf '\nПрактика завершена: ClearML модель опубликована, отчёт обновлён, GitHub обновлён.\n'

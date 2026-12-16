#!/usr/bin/env bash
# Запуск из чистой копии репозитория. День 28 для обучения и прогноза не нужен.
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin="${PYTHON:-.venv/bin/python}"
out=".cache/reproduce"

# Сначала проверяем исходные Parquet и эталонные таблицы EDA.
"$python_bin" -m src.verify
"$python_bin" scripts/cool_run.py src.ranking train --recipe personal_knn --out "$out"
"$python_bin" scripts/cool_run.py src.ranking predict --out "$out"
"$python_bin" scripts/cool_run.py src.ranking check --out "$out"
"$python_bin" -m src.verify --predictions "$out"

printf 'Готово\n%s/answer.csv\n%s/answer_extra.csv\n' "$out" "$out"

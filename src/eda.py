"""Расчёт и проверка агрегатов EDA в DuckDB."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import duckdb

ROOT = Path(__file__).resolve().parents[1]
FILES = ("history", "catalog", "requests", "requests_extra")
DAY = 86_400_000_000
# Номера дней, за которые измеряем контакты. День 28 оставлен для оценки модели.
DAYS = (15, 18, 21, 24, 26)
STEPS = ("01_profile", "02_anchors", "03_pairs", "04_segments")


def data_path():
    return Path(os.environ.get("I2I_DATA", Path.home() / "Desktop/public_dataset")).expanduser()


def connect(folder, temp, memory="5GB", threads=4):
    """Временные таблицы живут только в рамках подключения."""
    db = duckdb.connect(config={"threads": threads, "memory_limit": memory,
                                "temp_directory": str(temp), "preserve_insertion_order": False})
    for name in FILES:
        path = Path(folder) / f"{name}.parquet"
        if not path.is_file():
            db.close()
            raise FileNotFoundError(f"Файл не найден в I2I_DATA {path}")
        db.read_parquet(str(path)).create_view(name)
    db.execute("SET VARIABLE day_us = ?", [DAY])
    db.execute("CREATE TEMP TABLE folds(day INT, cut_us BIGINT)")
    db.executemany("INSERT INTO folds VALUES (?, ?)",
                   [(d - 1, (d - 29) * DAY) for d in DAYS] + [(28, 0)])
    return db


def step(db, name):
    if name not in STEPS:
        raise ValueError(name)
    start = perf_counter()
    db.execute((ROOT / "sql" / f"{name}.sql").read_text(encoding="utf-8"))
    print(f"{name}  {perf_counter() - start:.1f} с", flush=True)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(db):
    """Не выпускаем отчёт, если инварианты нарушены."""
    checks = {
        "Повтор item_id в каталоге": "SELECT items-distinct_items FROM result_catalog",
        "Неизвестный тип события": "SELECT sum(events-views-favorites-messages) FROM result_daily",
        "Событие вне 28 дней": "SELECT count(*) FROM result_daily WHERE day NOT BETWEEN 1 AND 28",
        "Потеря основного запроса": "SELECT count(*) FROM (FROM requests EXCEPT FROM requests_extra)",
        "Проблема с запросами": """
            SELECT count(*) FROM result_requests WHERE requests <> distinct_requests
            OR requests <> distinct_groups OR no_valid_anchor <> 0 OR requests <> among_latest""",
        "Дубли целевых пар": """
            SELECT count(*)-count(DISTINCT (day,user_id,item_id)) FROM targets""",
        "Утечка во времени или совпадение с якорем": """
            SELECT count(*) FROM targets WHERE last_view >= cut_us OR last_fav >= cut_us
            OR message_us < cut_us OR message_us >= cut_us + getvariable('day_us')
            OR item_id = anchor""",
        "Несовпадение числа контактов в когорте": """
            SELECT (SELECT sum(contacts) FROM result_conversion) -
                   (SELECT sum(viewed_6h) FROM result_folds)""",
    }
    for title, query in checks.items():
        if db.sql(query).fetchone()[0] != 0:
            raise ValueError(title)
    print(f"Проверок пройдено: {len(checks)}", flush=True)


def export(db, folder, out):
    out.mkdir(parents=True, exist_ok=True)
    tables = db.sql("""SELECT table_name FROM information_schema.tables
                       WHERE starts_with(table_name, 'result_') ORDER BY 1""").fetchall()
    outputs = {}
    for (table,) in tables:
        name = table.removeprefix("result_") + ".csv"
        db.sql(f"SELECT * FROM {table} ORDER BY ALL").write_csv(str(out / name), header=True)
        outputs[name] = checksum(out / name)
    inputs = {n + ".parquet": checksum(folder / (n + ".parquet")) for n in FILES}
    info = {"source_sha256": inputs, "csv_sha256": outputs, "target_days": DAYS,
            "duckdb": duckdb.__version__, "tie_break": "max(item_id)"}
    (out / "manifest.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print(f"Сохранено таблиц: {len(outputs)}", flush=True)


def run(folder, out, memory="5GB", threads=4):
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        with connect(folder, temp, memory, threads) as db:
            for name in STEPS:
                step(db, name)
            validate(db)
            export(db, folder, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data_path())
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "tables")
    parser.add_argument("--memory", default="5GB")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.data, args.out, args.memory, args.threads)

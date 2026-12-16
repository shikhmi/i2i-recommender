"""Эксперимент только на дне 26. Результаты сохраняются отдельно от основного пайплайна."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import implicit
import numpy as np

from .als import PARAMS, SOURCES, SQL, fingerprints, memory_mib, retrieve
from .als_compare import compare
from src.eda import ROOT, checksum, data_path
from src.evaluate import make_labels
from src.pipeline import session
from src.retrieval import prepare


def fit(args):
    started = perf_counter()
    info = dict(day=26, implicit=implicit.__version__, params=PARAMS,
                inputs=fingerprints(args.data), sql=checksum(SQL))
    with session(args) as db:
        prepare(db, 26)
        db.execute("""
            CREATE TEMP TABLE blocked AS SELECT DISTINCT user_id, item_id
            FROM past WHERE event_type='first_text_message'
        """)
        make_labels(db)
        # В разметке читаем только множество запросов для оценки.
        # Векторы всех пользователей сегмента обучаются до получения выдачи.
        requests = db.sql("""
            WITH exclusions AS (
                SELECT user_id, list(item_id ORDER BY item_id) AS banned
                FROM blocked GROUP BY user_id
            )
            SELECT request_id, user_id, anchor, microcat_id, region_id, banned
            FROM queries SEMI JOIN labels USING (request_id)
            LEFT JOIN exclusions USING (user_id)
            ORDER BY request_id
        """).fetchall()
        print("Запросов для оценки", len(requests))
        rows = db.sql(SQL.read_text(encoding="utf-8")).fetchnumpy()
    info["week_interactions"] = len(rows["item_id"])
    print("Недельная матрица, пар", info["week_interactions"])
    results, stats = retrieve(rows, requests)
    ids = sorted(results)
    out = {"qids": np.asarray(ids)}
    for j, source in enumerate(SOURCES):
        # Храним длины отдельно, так как ноль и отрицательные ID допустимы.
        out[source] = np.concatenate([results[qid][j] for qid in ids])
        out[source + "_n"] = np.asarray([len(results[qid][j]) for qid in ids], dtype=np.uint8)
    np.savez(args.out / "lists.npz", **out)
    info.update(stats, requests=len(ids), peak_mib=memory_mib(), elapsed=perf_counter()-started,
                archive=checksum(args.out / "lists.npz"))
    (args.out / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(stats, "Пик памяти, МиБ", info["peak_mib"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "compare", "all"])
    parser.add_argument("--out", type=Path, default=ROOT / ".cache" / "als26")
    parser.add_argument("--data", type=Path, default=data_path())
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory", default="5GB")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("fit", "all"):
        fit(args)
    if args.mode in ("compare", "all"):
        compare(args)


if __name__ == "__main__":
    main()

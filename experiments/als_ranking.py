"""Эксперимент с пятью признаками ALS. Отбор personal_knn и дни фиксированы."""
import argparse
import tempfile
from pathlib import Path
from time import perf_counter

import implicit
import numpy as np

from .als import ALS_FEATURES, PARAMS, SQL, fingerprints, memory_mib, retrieve
from src.eda import ROOT, checksum, data_path
from src.pipeline import session
from src.rank_audit import check_catalog, ensure
from src.ranker import TRAIN_DAYS, read_fold, training_rows
from src.ranking import read_json, write_json

BASE = ROOT / ".cache" / "ranking"
DEFAULT_OUT = ROOT / ".cache" / "als-ranking"
DAYS = (*TRAIN_DAYS, 26)


def feature_inputs(db):
    # rank_queries уже содержит нужное подмножество запросов. Цели для ALS не читаем.
    requests = db.sql("""
        WITH exclusions AS (
            SELECT user_id, list(item_id ORDER BY item_id) AS banned
            FROM blocked GROUP BY user_id
        )
        SELECT request_id, user_id, anchor, microcat_id, region_id, banned
        FROM rank_queries LEFT JOIN exclusions USING (user_id)
        ORDER BY request_id
    """).fetchall()
    return db.sql(SQL.read_text(encoding="utf-8")).fetchnumpy(), requests


def enrich(batch, rows, requests):
    candidates = {qid: batch.items[g] for qid, g in batch.groups()}
    outputs, stats = retrieve(rows, requests, candidates=candidates)
    values = np.concatenate([outputs[qid][2] for qid in batch.qids])
    ensure(len(values) == len(batch.x) and np.isfinite(values).all(), "Некорректные значения признаков ALS")
    for i, name in enumerate(ALS_FEATURES):
        batch.x[name] = values[:, i]
    return outputs, stats


def collect_day(args, day, out, reference=None):
    started = perf_counter()
    with session(args) as db:
        fold = read_fold(db, day, "personal_knn")
        if day == 26:
            check_catalog(db, fold.batch)
        rows, requests = feature_inputs(db)
    batch = fold.batch
    ensure([q[0] for q in requests] == batch.qids, "Порядок групп не совпал")
    outputs, stats = enrich(batch, rows, requests)
    del rows
    stats.update(day=day, candidates=len(batch.items), embedded=int(batch.x.als_has_embedding.sum()))
    arrays = dict(columns=np.array(batch.x.columns, dtype=str))
    if day in TRAIN_DAYS:
        part = training_rows(fold)
        arrays.update(x=part.x.to_numpy(), y=part.y, sizes=part.sizes, weights=part.weights)
        stats.update(part.stats)
    else:
        # Храним разметку отдельно от X для повторной оценки без нового обучения ALS.
        arrays.update(x=batch.x.to_numpy(), sizes=batch.sizes, items=batch.items, qids=batch.qids,
                      users=[q[1] for q in requests], requests=fold.requests,
                      targets=np.concatenate([fold.truth[q] for q in batch.qids]),
                      target_sizes=[len(fold.truth[q]) for q in batch.qids])
        stats.update(requests=fold.requests, nonempty=len(batch.qids))
        # Сверяем оба полных списка с экспериментом по отбору, если он уже проводился.
        if reference is not None:
            with np.load(reference, allow_pickle=False) as previous:
                ensure(previous["qids"].tolist() == batch.qids, "Другие запросы в предыдущем эксперименте")
                for j, name in enumerate(("als_user", "als_item")):
                    lists = [outputs[q][j] for q in batch.qids]
                    ensure(np.array_equal(previous[name], np.concatenate(lists)) and
                           np.array_equal(previous[name + "_n"], list(map(len, lists))),
                           "Другая выдача ALS на дне 26")
            stats["verified_lists"] = True
    path = out / f"day_{day}.npz"
    np.savez(path, **arrays)
    stats.update(seconds=perf_counter()-started, sha256=checksum(path))
    print(f"День {day} готов, вектор есть у {stats['embedded']}/{stats['candidates']} кандидатов")
    return stats


def collect(args):
    plan = read_json(BASE / "selection.json")
    inputs = fingerprints(args.data)
    ensure(all(plan["source_sha256"][k] == v for k, v in inputs.items()), "Изменились входные файлы")
    ensure(plan["recipe"] == "personal_knn" and plan["trees"] == 220 and len(plan["features"]) == 28
           and plan["train_days"] == list(TRAIN_DAYS), "Нужен исходный CatBoost на 28 признаках")
    previous = ROOT / ".cache" / "als26"
    reference = None
    if (previous / "fit.json").exists() and (previous / "lists.npz").exists():
        prior = read_json(previous / "fit.json")
        if prior["inputs"] == inputs and prior["params"] == PARAMS and prior["sql"] == checksum(SQL):
            reference = previous / "lists.npz"
    with tempfile.TemporaryDirectory(dir=args.out) as folder:
        stage = Path(folder)
        stats = [collect_day(args, day, stage, reference) for day in DAYS]
        manifest = dict(inputs=inputs, params=PARAMS, implicit=implicit.__version__, sql=checksum(SQL),
                        baseline=plan["model_sha256"], days=stats, peak_mib=memory_mib())
        write_json(stage / "folds.json", manifest)
        for file in stage.glob("*.npz"):
            file.replace(args.out / file.name)
        (stage / "folds.json").replace(args.out / "folds.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "train", "audit", "all"))
    parser.add_argument("--data", type=Path, default=data_path())
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory", default="5GB")
    args = parser.parse_args()
    if (args.out / "selection.json").exists():
        parser.error("Для эксперимента выбери отдельную папку через --out")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode in ("all", "collect"):
        collect(args)
    if args.mode != "collect":
        from .als_evaluate import run
        run(args)


if __name__ == "__main__":
    main()

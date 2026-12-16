"""Общие срезы для сравнения ранжирования и бинарной классификации."""
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.eda import ROOT, checksum
from src.pipeline import session
from src.rank_audit import check_catalog, ensure
from src.rank_features import Batch
from src.ranker import PARAMS, TRAIN_DAYS, Fold, read_fold
from src.ranking import input_hashes, read_json, write_json

BASE = ROOT / ".cache" / "ranking"
DAYS = (*TRAIN_DAYS, 26)
LENGTHS = (40, 80, 140, 220)


def check_baseline(args):
    plan = read_json(BASE / "selection.json")
    ensure(plan["recipe"] == "personal_knn" and plan["trees"] == 220
           and plan["validation_day"] == 26 and plan["train_days"] == list(TRAIN_DAYS)
           and len(plan["features"]) == 28 and plan["tested_trees"] == list(LENGTHS),
           "Нужен исходный CatBoostRanker personal_knn на 28 признаках")
    ensure(plan["params"] == {**PARAMS, "iterations": 220}, "Изменились параметры ранжировщика")
    ensure(input_hashes(args.data) == plan["source_sha256"], "Входные файлы изменились")
    ensure(checksum(BASE / "ranker.cbm") == plan["model_sha256"], "Изменился контрольный CatBoost")
    return plan


def targets(fold):
    """Метки присоединяем к уже сформированной сотне. Пропущенные цели не добавляем."""
    batch = fold.batch
    y = np.zeros(len(batch.items), dtype=np.uint8)
    counts = []
    for qid, group in batch.groups():
        y[group] = np.isin(batch.items[group], fold.truth[qid])
        counts.append(y[group].sum())
    positives = np.asarray(counts)
    mixed = (positives > 0) & (positives < batch.sizes)
    return y, mixed, positives == 0


def collect_day(args, day, folder, features):
    start = perf_counter()
    with session(args) as db:
        fold = read_fold(db, day, "personal_knn")
        batch = fold.batch
        if day == 26:
            check_catalog(db, batch)
            pairs = db.sql("SELECT request_id, user_id FROM rank_queries ORDER BY request_id").fetchall()
            ensure([p[0] for p in pairs] == batch.qids, "Нарушен порядок покупателей")
    ensure(batch.x.columns.tolist() == features, "Изменились признаки")
    ensure(np.isfinite(batch.x.to_numpy()).all(), "Некорректные значения признаков")
    arrays = dict(x=batch.x.to_numpy(), sizes=batch.sizes, columns=np.asarray(features))
    info = dict(day=day, requests=fold.requests, nonempty=len(batch.qids),
                candidates=len(batch.items), target_count=sum(map(len, fold.truth.values())))
    if day in TRAIN_DAYS:
        y, mixed, misses = targets(fold)
        arrays.update(y=y, mixed=mixed, misses=misses)
        rows = np.repeat(mixed, batch.sizes)
        info.update(train_groups=int(mixed.sum()), train_rows=int(rows.sum()),
                    train_positives=int(y[rows].sum()), misses=int(misses.sum()),
                    extra_rows=int(batch.sizes[misses].sum()))
    else:
        # В знаменателе метрики нужны все допустимые цели, включая отсутствующие в выдаче.
        arrays.update(qids=batch.qids, users=[p[1] for p in pairs], items=batch.items,
                      targets=np.concatenate([fold.truth[q] for q in batch.qids]),
                      target_sizes=[len(fold.truth[q]) for q in batch.qids])
    path = folder / f"day_{day}.npz"
    np.savez(path, **arrays)
    info.update(sha256=checksum(path), seconds=perf_counter() - start)
    print(f"Срез {day} сохранён, {info['candidates']} пар за {info['seconds']:.1f} с")
    return info


def check_counts(days):
    ensure([r["day"] for r in days] == list(DAYS), "Неверные дни")
    expected = pd.read_csv(BASE / "training.csv")
    actual = pd.DataFrame(days[:-1])[expected.columns]
    ensure(actual.equals(expected), "Изменились размеры обучающих групп PairLogit")


def collect(args, plan):
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        folder = Path(tmp)
        days = [collect_day(args, day, folder, plan["features"]) for day in DAYS]
        check_counts(days)
        write_json(folder / "folds.json", dict(days=days, features=plan["features"],
                   baseline=plan["model_sha256"], inputs=plan["source_sha256"]))
        for path in folder.glob("*.npz"):
            path.replace(args.out / path.name)
        (folder / "folds.json").replace(args.out / "folds.json")


def check_cache(out, plan):
    meta = read_json(out / "folds.json")
    ensure(meta["baseline"] == plan["model_sha256"] and meta["features"] == plan["features"]
           and meta["inputs"] == plan["source_sha256"], "Нужна повторная сборка срезов")
    check_counts(meta["days"])
    for row in meta["days"]:
        path = out / f"day_{row['day']}.npz"
        ensure(checksum(path) == row["sha256"], f"Изменился файл {path.name}")
    return meta


def frame(data, features):
    ensure(data["columns"].tolist() == features, "Неверный порядок признаков")
    x = pd.DataFrame(data["x"], columns=features)
    ensure(np.isfinite(x.to_numpy()).all() and len(x) == data["sizes"].sum(),
           "Ошибка в значениях или границах групп")
    return x


def sample(data, features, include_misses):
    x = frame(data, features)
    y = data["y"]
    sizes = data["sizes"]
    ensure(len(y) == len(x) and np.isin(y, [0, 1]).all(), "Неверная разметка")
    # Пустые списки дают нулевой вклад в обучение и не нарушают границы групп.
    totals = np.diff(np.r_[0, y.cumsum(dtype=np.int64)][np.r_[0, sizes.cumsum()]])
    mixed = (totals > 0) & (totals < sizes)
    misses = totals == 0
    ensure(np.array_equal(data["mixed"], mixed) and np.array_equal(data["misses"], misses),
           "Разметка не совпадает с масками групп")
    keep = np.repeat(mixed | misses if include_misses else mixed, sizes)
    return x.loc[keep].reset_index(drop=True), y[keep]


def validation(out, meta):
    with np.load(out / "day_26.npz", allow_pickle=False) as data:
        x = frame(data, meta["features"])
        qids = data["qids"].tolist()
        users = data["users"]
        parts = np.split(data["targets"], data["target_sizes"].cumsum()[:-1])
        truth = {q: labels.tolist() for q, labels in zip(qids, parts, strict=True)}
        batch = Batch(qids, data["sizes"], data["items"], x)
    stats = meta["days"][-1]
    ensure(len(qids) == len(users) == len(truth) == len(batch.sizes) == stats["nonempty"],
           "Изменился состав запросов")
    ensure(len(batch.items) == len(x) == stats["candidates"]
           and sum(map(len, truth.values())) == stats["target_count"], "Изменились кандидаты или цели")
    return Fold(26, stats["requests"], truth, batch, "personal_knn"), users

"""Logloss на двух обучающих выборках. Оцениваем по NDCG внутри запросов."""
import tempfile
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .classifier_data import BASE, LENGTHS, sample, validation
from src.eda import checksum
from src.rank_audit import ensure, recompute
from src.rank_comparison import checked_model, paired_change, per_request
from src.ranker import PARAMS, TRAIN_DAYS
from src.ranking import read_json, save_importance, write_json

VARIANTS = ("matched", "with_misses")
CONFIG = {**PARAMS, "iterations": max(LENGTHS), "loss_function": "Logloss"}


def training_set(folder, meta, variant):
    """Порядок дней, запросов и строк внутри запроса такой же, как у PairLogit."""
    ensure(variant in VARIANTS, "Неизвестный вариант")
    include_misses = variant == "with_misses"
    parts, labels = [], []
    for day, row in zip(TRAIN_DAYS, meta["days"][:-1], strict=True):
        ensure(row["day"] == day, "В обучение попал другой день")
        with np.load(folder / f"day_{day}.npz", allow_pickle=False) as data:
            x, y = sample(data, meta["features"], include_misses)
        n = row["train_rows"] + (row["extra_rows"] if include_misses else 0)
        ensure(len(y) == n and y.sum() == row["train_positives"], "Изменились метки")
        parts.append(x)
        labels.append(y)
    return pd.concat(parts, ignore_index=True), np.concatenate(labels)


def fit_one(out, meta, variant, stage):
    x, y = training_set(out, meta, variant)
    print(f"{variant} · строк {len(y)}, положительных {int(y.sum())}, признаков {x.shape[1]}")
    # Каждая пара запрос–кандидат имеет вес 1. Классы не балансируем.
    pool = Pool(x, label=y, thread_count=1)
    start = perf_counter()
    model = CatBoostClassifier(**CONFIG).fit(pool)
    seconds = perf_counter() - start
    model_path = stage / f"{variant}.cbm"
    model.save_model(str(model_path))
    print(f"{variant} · обучение заняло {seconds:.1f} с")
    return dict(rows=len(y), positives=int(y.sum()), seconds=seconds, sha256=checksum(model_path))


def train(out, meta):
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        fits = {name: fit_one(out, meta, name, stage) for name in VARIANTS}
        write_json(stage / "models.json", dict(fits=fits, params=CONFIG,
                   catboost=catboost.__version__, folds=checksum(out / "folds.json")))
        for name in VARIANTS:
            (stage / f"{name}.cbm").replace(out / f"{name}.cbm")
        (stage / "models.json").replace(out / "models.json")


def load_classifier(path, record, features):
    ensure(checksum(path) == record["sha256"], f"Изменился файл {path.name}")
    model = CatBoostClassifier()
    model.load_model(str(path))
    ensure(model.feature_names_ == features and model.tree_count_ == max(LENGTHS)
           and model.classes_.tolist() == [0, 1] and model.get_param("loss_function") == "Logloss",
           "Неверная схема классификатора")
    return model


def compare(fold, users, control, models):
    """Парные изменения считаются на всех запросах с целями, включая полные промахи."""
    scores = {n: per_request(fold, control, n) for n in LENGTHS}
    rows, final = [], {}
    for name, model in models.items():
        for trees in LENGTHS:
            values = per_request(fold, model, trees)
            change = paired_change(scores[trees], values, users)
            low, high = change.pop("ci95")
            rows.append(dict(variant=name, trees=trees, **change, low=low, high=high))
            print(f"{name:12s} {trees:3d}   {change['before']:.6f} → {change['after']:.6f}"
                  f"   Δ {change['delta']:+.6f}   [{low:+.6f}, {high:+.6f}]")
        # Отдельно проверяем полную модель через вероятности и прямой расчёт DCG.
        (recall, rrf, quality, ceiling), counts = recompute(fold, model)
        ensure(abs(quality - values.mean()) < 1e-10, "Независимый расчёт NDCG не совпал")
        final[name] = values
    common = dict(recall100=recall, rrf=rrf, ceiling=ceiling, misses=counts["no_hit"],
                  effect_of_misses=paired_change(final["matched"], final["with_misses"], users))
    return pd.DataFrame(rows), common


def verify_control(table, fold, common, expected):
    ref = expected.set_index("trees")
    ensure(len(fold.truth) == ref.loc[0, "nonempty"] and fold.requests == ref.loc[0, "requests"]
           and sum(map(len, fold.truth.values())) == ref.loc[0, "pairs"], "Изменились цели")
    ensure(common["misses"] == ref.loc[0, "misses"]
           and abs(common["recall100"] - ref.loc[0, "recall100"]) < 1e-10
           and abs(common["rrf"] - ref.loc[0, "ndcg10"]) < 1e-10, "Изменилась сотня")
    ensure(np.allclose(table.before, ref.loc[table.trees, "ndcg10"], rtol=0, atol=1e-10),
           "Не воспроизведены метрики PairLogit")


def audit(out, meta):
    record = read_json(out / "models.json")
    ensure(record["folds"] == checksum(out / "folds.json") and record["params"] == CONFIG,
           "Срезы или параметры изменились, повтори train")
    models = {name: load_classifier(out / f"{name}.cbm", record["fits"][name], meta["features"])
              for name in VARIANTS}
    control = checked_model(BASE / "ranker.cbm", meta["baseline"])
    ensure(control.feature_names_ == meta["features"] and control.tree_count_ == max(LENGTHS),
           "Неверная контрольная модель")
    fold, users = validation(out, meta)
    table, common = compare(fold, users, control, models)
    verify_control(table, fold, common, pd.read_csv(BASE / "metrics_26.csv"))
    report = dict(day=26, train_days=list(TRAIN_DAYS), requests=fold.requests, nonempty=len(fold.truth),
                  targets=sum(map(len, fold.truth.values())), candidates=len(fold.batch.items),
                  buyers=len(set(users)), baseline=meta["baseline"], features=meta["features"],
                  fixed_trees=max(LENGTHS), repeats=2000, seed=42, **record, **common)
    for name, model in models.items():
        save_importance(model, out / f"importance_{name}.csv")
    table.to_csv(out / "metrics_26.csv", index=False)
    write_json(out / "audit_26.json", report)
    print(f"Проверено {report['candidates']} пар. Recall@100 {report['recall100']:.6f}")

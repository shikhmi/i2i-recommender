"""Обучение и измерение качества на полных множествах целей."""

from dataclasses import dataclass, replace
from itertools import islice
from math import fsum
from typing import NamedTuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .evaluate import make_labels
from .metrics import ndcg_at_k, recall_at_k
from .rank_features import KNN_FEATURES, Batch, batches
from .retrieval import build, prepare

TRAIN_DAYS = (15, 18, 21, 24)
TREE_COUNTS = (40, 80, 140)
PARAMS = {
    "loss_function": "PairLogit",
    "iterations": max(TREE_COUNTS),
    "depth": 6,
    "learning_rate": 0.08,
    "l2_leaf_reg": 4,
    "random_seed": 42,
    "thread_count": 1,
    "task_type": "CPU",
    "allow_writing_files": False,
    "verbose": False,
}


@dataclass
class Fold:
    day: int
    requests: int
    truth: dict
    batch: Batch
    recipe: str = "personal"


def read_fold(db, day, recipe="personal", *, knn_features=None):
    print(f"Целевой день {day}", flush=True)
    prepare(db, day)
    build(db)
    make_labels(db)
    truth = dict(db.sql("FROM labels").fetchall())
    total = db.sql("SELECT count(*) FROM queries").fetchone()[0]
    if not truth:
        raise ValueError(f"День {day}. Нет запросов с целями")
    parts = list(batches(db, evaluation=True, recipe=recipe, knn_features=knn_features))
    data = Batch(
        [q for b in parts for q in b.qids],
        np.concatenate([b.sizes for b in parts]),
        np.concatenate([b.items for b in parts]),
        pd.concat([b.x for b in parts], ignore_index=True),
    )
    if data.qids != sorted(truth):
        raise ValueError("Запросы в признаках и разметке не совпали")
    print(
        f"  Запросов {total}, с целями {len(truth)}, целей {sum(map(len, truth.values()))}", flush=True
    )
    return Fold(day, total, truth, data, recipe)


def model_fold(fold, model):
    """Обе модели используют один порядок кандидатов. Различаются только столбцы."""
    if list(fold.batch.x.columns) == model.feature_names_:
        return fold
    base = fold.batch.x.drop(columns=list(KNN_FEATURES), errors="ignore")
    if list(base.columns) != model.feature_names_:
        raise ValueError("Признаки отличаются от базовой схемы")
    return replace(fold, batch=replace(fold.batch, x=base))


class TrainingPart(NamedTuple):
    x: pd.DataFrame
    y: np.ndarray
    sizes: list
    weights: list
    stats: dict


def training_rows(fold):
    """Для PairLogit нужна хотя бы одна пара с разной релевантностью внутри запроса."""
    b = fold.batch
    labels = np.zeros(len(b.x), dtype=np.uint8)
    keep = np.zeros(len(b.x), dtype=bool)
    sizes, weights = [], []
    for qid, group in b.groups():
        hit = np.isin(b.items[group], fold.truth[qid])
        positives, n = int(hit.sum()), len(hit)
        if 0 < positives < n:
            keep[group] = True
            labels[group] = hit
            sizes.append(n)
            # В группе P*N сравнимых пар. Суммарный вес таких пар одинаков у запросов.
            weights.append(100.0 / (positives * (n - positives)))
    y = labels[keep]
    stats = {
        "day": fold.day,
        "requests": fold.requests,
        "nonempty": len(fold.truth),
        "train_groups": len(sizes),
        "train_rows": len(y),
        "train_positives": int(y.sum()),
    }
    return TrainingPart(b.x.loc[keep].reset_index(drop=True), y, sizes, weights, stats)


def fit(parts, *, knn_features=False, iterations=PARAMS["iterations"]):
    frames, labels, counts, weights, _ = zip(*parts)
    if not knn_features:
        frames = [frame.drop(columns=list(KNN_FEATURES), errors="ignore") for frame in frames]
    x = pd.concat(frames, ignore_index=True)
    if x.empty:
        raise ValueError("Нет групп с положительными и отрицательными примерами")
    sizes = np.concatenate(counts).astype(np.int32)
    pool = Pool(
        x,
        label=np.concatenate(labels),
        thread_count=1,
        group_id=np.repeat(np.arange(len(sizes)), sizes),
        group_weight=np.repeat(np.concatenate(weights), sizes),
    )
    return CatBoostRanker(**{**PARAMS, "iterations": iterations}).fit(pool)


def score(batch, model, trees=0):
    if not len(batch.items):
        return np.empty(0)
    if list(batch.x.columns) != model.feature_names_:
        raise ValueError("Схема признаков отличается от обученной модели")
    if isinstance(model, CatBoostClassifier):
        # predict без prediction_type возвращает метки 0/1 и теряет порядок внутри класса.
        return model.predict(batch.x, prediction_type="RawFormulaVal", ntree_end=trees, thread_count=1)
    return model.predict(batch.x, ntree_end=trees, thread_count=1)


def rerank(items, scores):
    """При одинаковом прогнозе сохраняем порядок Personal RRF."""
    if scores is None:
        return items
    return items[np.argsort(-scores, kind="stable")]


def evaluate(fold, model=None, counts=()):
    """Метрики на запросах с целями, в том числе при промахе всех источников."""
    b, truth = fold.batch, fold.truth
    recall, oracle = [], []
    for qid, group in b.groups():
        ids = b.items[group].tolist()
        targets = truth[qid]
        recall.append(recall_at_k(targets, ids))
        # Лучшая достижимая перестановка. Никакие пропущенные цели не добавляются.
        hits = sorted(set(targets).intersection(ids))
        oracle.append(ndcg_at_k(targets, hits))
    n = len(truth)
    common = {
        "day": fold.day,
        "requests": fold.requests,
        "nonempty": n,
        "pairs": sum(map(len, truth.values())),
        "recall100": fsum(recall) / n,
        "recall100_all": fsum(recall) / fold.requests,
        "misses": recall.count(0),
        "oracle_ndcg10": fsum(oracle) / n,
    }
    rows = []
    for trees in (0, *counts):
        scores = score(b, model, trees) if trees else None
        metrics = []
        for qid, group in b.groups():
            ranked = rerank(b.items[group], scores[group] if trees else None)
            metrics.append(ndcg_at_k(truth[qid], ranked[:10].tolist()))
        avg = fsum(metrics) / n
        rows.append(
            dict(
                method="catboost" if trees else fold.recipe,
                trees=trees,
                **common,
                ndcg10=avg,
                ndcg10_all=fsum(metrics) / fold.requests,
                delta=avg - rows[0]["ndcg10"] if trees else 0.0,
            )
        )
        print(
            f"  {rows[-1]['method']:9} {trees:3d}   Recall@100 {common['recall100']:.6f}"
            f"   NDCG@10 {avg:.6f}   Δ {rows[-1]['delta']:+.6f}",
            flush=True,
        )
    print(f"  Потолок NDCG@10 на этих кандидатах {common['oracle_ndcg10']:.6f}", flush=True)
    return rows


def select(rows):
    """При равенстве качества выигрывает более простой метод."""
    return max(rows, key=lambda row: (row["ndcg10"], -row["trees"]))


def examples(fold, model, limit=40):
    """Примеры для локального разбора. Цели добавляются в копию после прогноза."""
    b = fold.batch
    samples = []
    for i, (qid, group) in enumerate(islice(b.groups(), limit), start=1):
        frame = b.x.iloc[group].copy()
        if frame.empty:
            continue
        values = model.predict(frame, thread_count=1)
        order = np.argsort(-values, kind="stable")
        frame["case_id"] = i
        frame["item_id"] = b.items[group]
        frame["cb_score"] = values
        frame["cb_rank"] = np.argsort(order) + 1
        frame["target"] = frame.item_id.isin(fold.truth[qid]).astype(int)
        frame["n_targets"] = len(fold.truth[qid])
        samples.append(frame)
    return pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()

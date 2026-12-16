"""Парная проверка ранжировщиков на одном наборе запросов и кандидатов."""

import json
from math import fsum

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from .eda import checksum
from .metrics import ndcg_at_k
from .ranker import model_fold, rerank, score


def per_request(fold, model, trees):
    """Один NDCG на запрос, включая запросы без попаданий в сотню."""
    batch = model_fold(fold, model).batch
    scores = score(batch, model, trees)
    return np.array([
        ndcg_at_k(fold.truth[qid], rerank(batch.items[group], scores[group])[:10].tolist())
        for qid, group in batch.groups()
    ])


def paired_change(before, after, users, repeats=2000, seed=42):
    """Каждый раз выбираем покупателей с возвращением и усредняем по их запросам."""
    delta = after - before
    _, index = np.unique(users, return_inverse=True)
    sizes = np.bincount(index)
    sums = np.bincount(index, weights=delta)
    rng = np.random.default_rng(seed)
    draws = np.empty(repeats)
    for i in range(repeats):
        selected = rng.integers(len(sizes), size=len(sizes))
        draws[i] = sums[selected].sum() / sizes[selected].sum()
    return {
        "before": fsum(before) / len(before),
        "after": fsum(after) / len(after),
        "delta": fsum(delta) / len(delta),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "improved": int((delta > 1e-12).sum()),
        "worsened": int((delta < -1e-12).sum()),
        "unchanged": int((np.abs(delta) <= 1e-12).sum()),
    }


def checked_model(path, digest):
    if checksum(path) != digest:
        raise ValueError(f"Файл {path.name} изменился после обучения")
    model = CatBoostRanker()
    model.load_model(str(path))
    return model


def compare_trials(out, plan, fold, users, baseline=None):
    """Проверить обе схемы признаков и отделить их эффект от переобучения."""
    table = pd.read_csv(out / "comparison_26.csv")
    best = table.query("trees > 0").sort_values(["ndcg10", "trees"], ascending=[False, True]).iloc[0]
    if (best.features, best.trees) != (plan["feature_set"], plan["best_catboost_trees"]):
        raise ValueError("Выбранный вариант отличается от лучшего при сравнении признаков")
    scores = {}
    for variant, digest in plan["trial_sha256"].items():
        model = checked_model(out / f"full_{variant}.cbm", digest)
        for trees in plan["tested_trees"]:
            values = per_request(fold, model, trees)
            expected = table.loc[(table.features == variant) & (table.trees == trees), "ndcg10"].item()
            if not np.isclose(values.mean(), expected, rtol=0, atol=1e-10):
                raise ValueError(f"Не воспроизведён NDCG@10 для {variant} на {trees} деревьях")
            scores[variant, trees] = values

    changes = {}
    for trees in (140, 220):
        changes[f"features_{trees}"] = paired_change(scores["base", trees], scores["knn", trees], users)

    if baseline is not None:
        old = json.loads((baseline / "selection.json").read_text(encoding="utf-8"))
        if (old.get("recipe", "personal") != "personal" or old["method"] != "catboost"
                or old["trees"] != 140 or old["source_sha256"] != plan["source_sha256"]
                or old["train_days"] != plan["train_days"] or old["validation_day"] != 26):
            raise ValueError("Для сравнения нужна исходная модель personal на тех же данных")
        model = checked_model(baseline / "ranker.cbm", old["model_sha256"])
        original = per_request(fold, model, 140)
        changes["retrain_140"] = paired_change(original, scores["base", 140], users)
        chosen = scores[plan["feature_set"], plan["best_catboost_trees"]]
        changes["best_catboost_vs_original"] = paired_change(original, chosen, users)
    return {"users": len(set(users)), "repeats": 2000, "seed": 42, "changes": changes}

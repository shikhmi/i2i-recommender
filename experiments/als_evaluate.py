"""Парное сравнение CatBoost на 28 и 33 признаках без замены основной модели."""
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .als import ALS_FEATURES, PARAMS as ALS_PARAMS, SQL, fingerprints, memory_mib
from src.eda import ROOT, checksum
from src.rank_audit import ensure, recompute
from src.rank_comparison import checked_model, paired_change, per_request
from src.rank_features import Batch
from src.ranker import PARAMS, TRAIN_DAYS, Fold, TrainingPart, fit
from src.ranking import read_json, save_importance, write_json

LENGTHS = (40, 80, 140, 220)
BASE = ROOT / ".cache" / "ranking"


def check_cache(args):
    plan = read_json(BASE / "selection.json")
    meta = read_json(args.out / "folds.json")
    ensure(meta["inputs"] == fingerprints(args.data), "После расчёта изменились данные")
    ensure(meta["sql"] == checksum(SQL) and meta["params"] == ALS_PARAMS, "Изменились настройки ALS")
    ensure(meta["baseline"] == plan["model_sha256"], "Сменился исходный ранжировщик")
    ensure(plan["params"] == {**PARAMS, "iterations": max(LENGTHS)}, "Параметры CatBoost изменились")
    ensure([row["day"] for row in meta["days"]] == [*TRAIN_DAYS, 26], "Неверные дни")
    baseline = pd.read_csv(BASE / "training.csv")
    current = pd.DataFrame(meta["days"][:-1])[baseline.columns]
    ensure(current.equals(baseline), "Размеры обучающих групп отличаются от исходных")
    for row in meta["days"]:
        day = row["day"]
        ensure(checksum(args.out / f"day_{day}.npz") == row["sha256"], f"Изменился срез {day}")
    return meta, plan


def read_frame(data, features):
    columns = data["columns"].tolist()
    ensure(columns == features + list(ALS_FEATURES), "Нарушена схема признаков")
    x = pd.DataFrame(data["x"], columns=columns)
    ensure(np.isfinite(x.to_numpy()).all(), "Некорректные признаки")
    ensure(len(x) == data["sizes"].sum(), "Границы групп не совпали с числом строк")
    ensure(x.als_has_embedding.isin([0, 1]).all(), "Неверный индикатор наличия вектора")
    ensure(x.als_anchor_similarity.abs().max() <= 1 + 1e-6, "Неверное значение косинуса")
    ranks = x[["als_user_rank", "als_item_rank"]].to_numpy()
    ensure(((ranks >= 1) & (ranks <= 101) & (ranks == ranks.astype(int))).all(),
           "Ожидаются позиции от 1 до 100 или значение 101")
    missing = x.loc[x.als_has_embedding == 0, list(ALS_FEATURES)].to_numpy()
    ensure((missing == [0, 0, 101, 101, 0]).all(), "Неверное заполнение пропусков ALS")
    return x


def train(out, meta, plan):
    parts = []
    for row in meta["days"][:-1]:
        with np.load(out / f"day_{row['day']}.npz", allow_pickle=False) as data:
            x = read_frame(data, plan["features"])
            ensure(len(x) == len(data["y"]) == row["train_rows"], "Разметка не совпадает с признаками")
            parts.append(TrainingPart(x, data["y"], data["sizes"], data["weights"], row))
    print(f"Обучение на {sum(len(p.y) for p in parts)} строках, 33 признака, один поток")
    start = perf_counter()
    model = fit(parts, knn_features=True, iterations=max(LENGTHS))
    seconds = perf_counter() - start
    with tempfile.TemporaryDirectory(dir=out) as folder:
        path = Path(folder) / "als_ranker.cbm"
        model.save_model(str(path))
        record = dict(model_sha256=checksum(path), folds_sha256=checksum(out / "folds.json"),
                      params=plan["params"], features=model.feature_names_, fit_seconds=seconds)
        write_json(path.with_suffix(".json"), record)
        path.replace(out / path.name)
        path.with_suffix(".json").replace(out / "als_ranker.json")
    print(f"Модель обучена за {seconds:.1f} с")


def validation(out, features):
    with np.load(out / "day_26.npz", allow_pickle=False) as data:
        frame = read_frame(data, features)
        qids = data["qids"].tolist()
        users = data["users"]
        parts = np.split(data["targets"], data["target_sizes"].cumsum()[:-1])
        truth = {qid: values.tolist() for qid, values in zip(qids, parts, strict=True)}
        batch = Batch(qids, data["sizes"], data["items"], frame)
        fold = Fold(26, int(data["requests"]), truth, batch, "personal_knn")
    ensure(len(users) == len(qids) == len(truth) == len(batch.sizes), "Потеряны запросы")
    ensure(len(batch.items) == len(frame), "Изменилось число кандидатов")
    control = replace(fold, batch=replace(batch, x=frame[features]))
    return control, fold, users


def by_history(batch, before, after, users):
    """Разбиваем по числу доступных личных альтернатив до границы среза."""
    history = batch.x.n_history.to_numpy()
    sizes = np.array([history[g.start] if g.start < g.stop else -1 for _, g in batch.groups()])
    groups = {"empty_pool": sizes < 0, "no_history": sizes == 0, "with_history": sizes > 0}
    result = {}
    for name, mask in groups.items():
        if mask.any():
            change = paired_change(before[mask], after[mask], users[mask])
            low, high = change.pop("ci95")
            result[name] = dict(requests=int(mask.sum()), low=low, high=high, **change)
    return result


def evaluate_models(control, extended, users, base_model, als_model):
    # Обе схемы используют один массив item_id, одинаковые группы и одно множество целей.
    metrics = []
    for trees in LENGTHS:
        before = per_request(control, base_model, trees)
        after = per_request(extended, als_model, trees)
        change = paired_change(before, after, users)
        low, high = change.pop("ci95")
        metrics.append(dict(trees=trees, **change, low=low, high=high))
        print(f"  {trees:3d} деревьев   {change['before']:.6f} → {change['after']:.6f}"
              f"   Δ {change['delta']:+.6f}   [{low:+.6f}, {high:+.6f}]")
    # Дополнительный прямой расчёт по местам попаданий с полным знаменателем.
    (recall, rrf, quality, ceiling), changes = recompute(extended, als_model)
    ensure(abs(quality - metrics[-1]["after"]) < 1e-10, "Независимый NDCG не совпал")
    history = by_history(extended.batch, before, after, users)
    return pd.DataFrame(metrics), dict(recall100=recall, rrf_ndcg10=rrf, history=history,
                                      ceiling=ceiling, misses=changes["no_hit"])


def audit(out, meta, plan):
    record = read_json(out / "als_ranker.json")
    ensure(record["folds_sha256"] == checksum(out / "folds.json"), "Нужно повторить train после collect")
    model = checked_model(out / "als_ranker.cbm", record["model_sha256"])
    old = checked_model(BASE / "ranker.cbm", plan["model_sha256"])
    ensure(old.tree_count_ == model.tree_count_ == max(LENGTHS), "Неверное число деревьев")
    control, fold, users = validation(out, plan["features"])
    table, common = evaluate_models(control, fold, users, old, model)
    ref = pd.read_csv(BASE / "metrics_26.csv").set_index("trees")
    expected = ref.loc[list(LENGTHS)]
    ensure(np.allclose(table.before, expected.ndcg10, rtol=0, atol=1e-10),
           "Не воспроизвелись контрольные NDCG@10")
    ensure(np.isclose(ref.loc[0, "recall100"], common["recall100"], rtol=0, atol=1e-10)
           and np.isclose(ref.loc[0, "ndcg10"], common["rrf_ndcg10"], rtol=0, atol=1e-10)
           and ref.loc[0, "misses"] == common["misses"], "Изменилось качество сотни")
    ensure(len(fold.truth) == ref.loc[0, "nonempty"]
           and sum(map(len, fold.truth.values())) == ref.loc[0, "pairs"], "Изменились цели")
    best = table.loc[table.after.idxmax()]
    report = dict(day=26, requests=fold.requests, nonempty=len(fold.truth), buyers=len(set(users)),
                  targets=sum(map(len, fold.truth.values())), candidates=len(fold.batch.items),
                  embedded=int(fold.batch.x.als_has_embedding.sum()), **common,
                  baseline=plan["model_sha256"], model=record["model_sha256"],
                  train_days=plan["train_days"], als=meta["params"], catboost=record["params"],
                  fixed_trees=max(LENGTHS), best_als_trees=int(best.trees), seed=42, repeats=2000,
                  fit_seconds=record["fit_seconds"], collection_peak_mib=meta["peak_mib"],
                  peak_mib=memory_mib())
    save_importance(model, out / "importance_33.csv")
    table.to_csv(out / "metrics_26.csv", index=False)
    write_json(out / "audit_26.json", report)
    print(f"Проверено {report['candidates']} пар. Recall@100 {report['recall100']:.6f}")


def run(args):
    meta, plan = check_cache(args)
    if args.mode in ("all", "train"):
        train(args.out, meta, plan)
    audit(args.out, meta, plan)

"""Повторная проверка полного среза дня 26 на сохранённой модели."""

import json
import math

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker

from .eda import ROOT, checksum
from .pipeline import session
from .rank_comparison import compare_trials
from .ranker import model_fold, read_fold


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def check_catalog(db, batch):
    # Независимая сверка каждой пары с каталогом и прошлыми контактами.
    candidates = pd.DataFrame(
        {
            "request_id": np.repeat(np.array(batch.qids, dtype=object), batch.sizes),
            "item_id": batch.items,
        }
    )
    db.register("audit_candidates", candidates)
    bad = db.sql("""
        WITH contacts AS (
            SELECT DISTINCT user_id, item_id FROM history
            WHERE event_type = 'first_text_message'
              AND event_time_offset_us < getvariable('cut')
        )
        SELECT count(*) FROM audit_candidates p
        LEFT JOIN queries q ON p.request_id=q.request_id
        LEFT JOIN catalog c ON c.item_id=p.item_id
        LEFT JOIN contacts m ON q.user_id=m.user_id AND m.item_id=p.item_id
        WHERE q.request_id IS NULL OR c.item_id IS NULL OR p.item_id=q.anchor
           OR c.region_id IS NULL OR c.region_id IS DISTINCT FROM q.region_id
           OR c.microcat_id IS DISTINCT FROM q.microcat_id OR m.item_id IS NOT NULL
    """).fetchone()[0]
    ensure(not bad, f"Недопустимых кандидатов {bad}")
    return len(candidates)


def recompute(fold, model):
    """Вычислить метрики напрямую через скидки, без функций оценивания из проекта."""
    b = fold.batch
    ensure(np.isfinite(b.x.to_numpy()).all(), "В признаках есть NaN или бесконечность")
    ensure(
        not set(b.x.columns) & {"target", "user_id", "request_id", "item_id", "n_targets"},
        "Найдены служебные поля в признаках",
    )
    if isinstance(model, CatBoostClassifier):
        scores = model.predict_proba(b.x, thread_count=1)[:, 1]
    else:
        scores = model.predict(b.x, thread_count=1)
    ensure(np.isfinite(scores).all(), "В прогнозах есть NaN или бесконечность")
    discount = 1 / np.log2(np.arange(2, 12))
    values = []
    for qid, group in b.groups():
        ids = b.items[group]
        ensure(len(set(ids)) == len(ids) <= 100, "Повторы или превышение лимита кандидатов")
        targets = set(fold.truth[qid])
        denom = discount[: len(targets)].sum()
        hits = np.array([int(item in targets) for item in ids], dtype=int)
        n_hits = int(hits.sum())
        pred = scores[group]
        positions = sorted(range(len(ids)), key=lambda j: -pred[j])
        ranked = hits[positions]
        base = hits[:10] @ discount[: len(hits)]
        cb = ranked[:10] @ discount[: len(ranked)]
        values.append((n_hits / len(targets), base / denom, cb / denom, discount[:n_hits].sum() / denom))
    means = [math.fsum(col) / len(values) for col in zip(*values)]
    # Запросы с полным промахом входят и в среднее, и в число ничьих.
    delta = np.array([cb - base for _, base, cb, _ in values])
    changes = {
        "improved": int((delta > 1e-12).sum()),
        "unchanged": int((np.abs(delta) <= 1e-12).sum()),
        "worsened": int((delta < -1e-12).sum()),
        "no_hit": sum(recall == 0 for recall, *_ in values),
    }
    return means, changes


def audit(args, plan):
    """Заново построить день 26 и независимо проверить лучший CatBoost и исходный порядок RRF."""
    out = args.out
    ensure(plan["train_days"] == [15, 18, 21, 24] and plan["validation_day"] == 26,
           "Нарушено временное разбиение")
    ensure(checksum(out / "ranker.cbm") == plan["model_sha256"], "Файл модели изменился")
    training = pd.read_csv(out / "training.csv")
    ensure(training.day.tolist() == plan["train_days"], "Некорректные дни обучения")
    metrics = pd.read_csv(out / "metrics_26.csv")
    ensure(metrics.day.eq(26).all(), "Некорректный день валидации")
    ensure(metrics.trees.tolist() == [0, *plan["tested_trees"]], "Не совпали варианты модели")
    model = CatBoostRanker()
    model.load_model(str(out / "ranker.cbm"))
    ensure(model.tree_count_ == plan["best_catboost_trees"], "Изменилось число деревьев")
    print("Перестраиваю срез 26 для проверки сохранённой модели.", flush=True)
    compare = "knn" in plan.get("trial_sha256", {})
    if getattr(args, "baseline", None) and not compare:
        raise ValueError("Для сравнения нужны обе модели, обученные на personal_knn")
    with session(args) as db:
        full = read_fold(db, 26, plan.get("recipe", "personal"),
                         knn_features=compare or "rank_knn" in plan["features"])
        n = check_catalog(db, full.batch)
        if compare:
            # Идентификатор покупателя нужен только для парной проверки.
            lookup = dict(db.sql("SELECT request_id, user_id FROM queries SEMI JOIN labels USING (request_id)").fetchall())
            users = [lookup[qid] for qid in full.batch.qids]
    fold = model_fold(full, model)
    ensure(model.feature_names_ == list(fold.batch.x.columns), "Схема признаков изменилась")
    counts = (fold.requests, len(fold.truth), sum(map(len, fold.truth.values())))
    ensure((metrics[["requests", "nonempty", "pairs"]] == counts).all().all(),
           "Не совпали размеры среза 26")

    # Эталонные агрегаты относятся только к исходным Parquet соревнования.
    reference = ROOT / "reference.json"
    if reference.exists():
        ref = json.loads(reference.read_text(encoding="utf-8"))
        if ref["source_sha256"] == plan["source_sha256"]:
            path = ROOT / "reports/tables/folds.csv"
            ensure(checksum(path) == ref["csv_sha256"]["folds.csv"], "Изменился отчёт EDA")
            expected = pd.read_csv(path).set_index("target_day")
            for entry in training.itertuples():
                day = expected.loc[entry.day]
                ensure((entry.requests, entry.nonempty) == (day.requests, day.positive_requests),
                       f"Число запросов отличается от EDA для дня {entry.day}")
            day = expected.loc[26]
            ensure(counts == (day.requests, day.positive_requests, day.target_pairs),
                   "Срез дня 26 отличается от EDA")
    (recall, base, cb, upper), changes = recompute(fold, model)
    ensure(metrics.misses.eq(changes["no_hit"]).all(), "Не совпало число полных промахов")
    selected = metrics[metrics.trees == model.tree_count_].iloc[0]
    ensure(np.allclose(metrics.recall100, recall, atol=1e-10, rtol=0), "Расхождение Recall@100")
    ensure(
        np.allclose(
            [metrics.iloc[0].ndcg10, selected.ndcg10, selected.oracle_ndcg10],
            [base, cb, upper],
            atol=1e-10,
            rtol=0,
        ),
        "Расхождение NDCG@10",
    )
    ensure(max(base, cb) <= upper + 1e-10, "Нарушена верхняя граница NDCG")
    best = metrics.sort_values(["ndcg10", "trees"], ascending=[False, True]).iloc[0]
    ensure((plan["method"], plan["trees"]) == (best.method, best.trees), "Ошибка выбора модели")
    info = {
        "day": 26,
        "model_sha256": plan["model_sha256"],
        "requests": fold.requests,
        "nonempty": len(fold.truth),
        "targets": sum(map(len, fold.truth.values())),
        "candidate_rows_checked": n,
        "queries_by_ndcg_change": changes,
        "recall100": recall,
        "recipe": fold.recipe,
        f"{fold.recipe}_ndcg10": base,
        "catboost_ndcg10": cb,
        "catboost_delta": cb - base,
        "ceiling": upper,
        "best_catboost_trees": model.tree_count_,
        "selected": plan["method"],
        "variants": metrics[["method", "trees", "ndcg10"]].to_dict("records"),
        "versions": plan["versions"],
    }
    if compare:
        info["feature_set"] = plan["feature_set"]
        info["paired"] = compare_trials(out, plan, full, users, getattr(args, "baseline", None))
    return info

"""Вклад ALS при одинаковом бюджете и одной сохранённой модели CatBoost."""
import json
from math import fsum
from time import perf_counter

import numpy as np
import pandas as pd

from .als import PARAMS, SOURCES, SQL, fingerprints, memory_mib
from src.eda import ROOT, checksum
from src.evaluate import make_labels
from src.metrics import ndcg_at_k, recall_at_k
from src.pipeline import session
from src.rank_audit import check_catalog, ensure
from src.rank_comparison import checked_model, paired_change
from src.rank_features import Batch, FeatureStore, add_knn_features, source_features
from src.ranker import rerank, score
from src.retrieval import RECIPES, build, contributions, fuse, prepare, sources

BASE = "personal_knn"
WEIGHTS = (0.3, 0.8, 1.6)


def mixtures():
    yield BASE, 0, 0
    for weight in WEIGHTS:
        yield f"user_{weight}", weight, 0
        yield f"item_{weight}", 0, weight
        yield f"both_{weight}", weight / 2, weight / 2


def points(user, item):
    result = contributions(BASE)
    k = RECIPES[BASE][0]
    for name, weight in zip(SOURCES, [user, item]):
        if weight:
            result[name] = [weight / (k + i) for i in range(1, 101)]
    return result


def check_lists(db, archive, qids):
    checked = 0
    with np.load(archive, allow_pickle=False) as saved:
        ensure(saved["qids"].tolist() == qids, "Запросы в кеше ALS и текущем срезе различаются")
        pools = {}
        for source in SOURCES:
            sizes = saved[source + "_n"].astype(np.int32)
            ids = saved[source]
            ensure(len(sizes) == len(qids) and sizes.max() <= 100 and sizes.sum() == len(ids),
                   "Нарушена длина списков ALS")
            candidates = Batch(qids, sizes, ids, pd.DataFrame())
            checked += check_catalog(db, candidates)
            db.unregister("audit_candidates")
            pools[source] = [ids[group].tolist() for _, group in candidates.groups()]
    return pools, checked


def summarize(targets, lists):
    recall = np.array([recall_at_k(t, ids) for t, ids in zip(targets, lists, strict=True)])
    ndcg = np.array([ndcg_at_k(t, ids) for t, ids in zip(targets, lists, strict=True)])
    result = dict(recall100=fsum(recall) / len(recall), ndcg10=fsum(ndcg) / len(ndcg),
                  misses=int((recall == 0).sum()), mean_size=fsum(map(len, lists)) / len(lists))
    return result, recall


def novelty(targets, base, additional):
    """Диагностика объединения без ограничения длины. В топ-100 часть целей вытеснится."""
    added = rescued = 0
    shares = []
    for truth, current, extra in zip(targets, base, additional, strict=True):
        original = truth.intersection(current)
        new = truth.intersection(extra) - original
        added += len(new)
        rescued += int(not original and bool(new))
        shares.append((len(original) + len(new)) / len(truth))
    return dict(extra_targets=added, rescued_before_limit=rescued,
                union_recall=fsum(shares) / len(shares))


def evaluate_mix(rows, targets, store, model, weights):
    """Собираем заново те же 28 признаков, включая текущую позицию RRF."""
    lists, ndcg = [], []
    for offset in range(0, len(rows), 1024):
        subset = rows[offset:offset+1024]
        batch = store.enrich(source_features(subset, weights))
        add_knn_features(batch, subset)
        predictions = score(batch, model)
        for j, (_, group) in enumerate(batch.groups(), start=offset):
            ids = batch.items[group]
            lists.append(ids.tolist())
            ranked = rerank(ids, predictions[group])[:10]
            ndcg.append(ndcg_at_k(targets[j], ranked.tolist()))
    metrics, recall = summarize(targets, lists)
    metrics["catboost_ndcg10"] = fsum(ndcg) / len(ndcg)
    return metrics, recall, np.array(ndcg)


def comparison(rows, targets, users, store, model):
    original = points(0, 0)
    base = [fuse(pools, original) for _, pools in rows]
    extra = {key: [pools[key] for _, pools in rows] for key in SOURCES}
    signals = {}
    for name, lists in extra.items():
        metrics, _ = summarize(targets, lists)
        signals[name] = {**metrics, **novelty(targets, base, lists)}
    both = [a + b for a, b in zip(*extra.values(), strict=True)]
    signals["both"] = novelty(targets, base, both)
    print("Самостоятельные источники и объединение до лимита", signals)

    table, paired = [], {}
    for name, user_weight, item_weight in mixtures():
        metrics, rec, ndcg = evaluate_mix(rows, targets, store, model, points(user_weight, item_weight))
        if name == BASE:
            base_rec, base_ndcg = rec, ndcg
        else:
            paired[name] = dict(recall100=paired_change(base_rec, rec, users),
                                ndcg10=paired_change(base_ndcg, ndcg, users))
        table.append(dict(method=name, user_weight=user_weight, item_weight=item_weight, **metrics,
                          rescued=int(((base_rec == 0) & (rec > 0)).sum()),
                          lost=int(((base_rec > 0) & (rec == 0)).sum())))
        print(f"{name:14} Recall@100 {metrics['recall100']:.6f}   RRF {metrics['ndcg10']:.6f}"
              f"   CatBoost {metrics['catboost_ndcg10']:.6f}   промахов {metrics['misses']}")
    return pd.DataFrame(table), signals, paired


def compare(args):
    start = perf_counter()
    out = args.out
    train = ROOT / ".cache" / "ranking"
    info = json.loads((out / "fit.json").read_text())
    plan = json.loads((train / "selection.json").read_text())
    archive = out / "lists.npz"
    ensure(info["day"] == 26 and info["params"] == PARAMS and info["sql"] == checksum(SQL)
           and info["archive"] == checksum(archive), "Конфигурация или кеш ALS изменились, повтори fit")
    ensure(info["inputs"] == fingerprints(args.data)
           and all(plan["source_sha256"][k] == v for k, v in info["inputs"].items()),
           "Исходные данные отличаются от данных обучения")
    ensure(plan["recipe"] == BASE and plan["feature_set"] == "knn" and plan["trees"] == 220
           and plan["train_days"] == [15, 18, 21, 24], "Нужен CatBoost на 220 деревьях с UserKNN")
    model = checked_model(train / "ranker.cbm", plan["model_sha256"])
    with session(args) as db:
        prepare(db, 26)
        build(db)
        make_labels(db)
        total = db.sql("SELECT count(*) FROM queries").fetchone()[0]
        db.execute("CREATE TEMP VIEW rank_queries AS FROM queries SEMI JOIN labels USING (request_id)")
        records = db.sql("""SELECT request_id, user_id, relevant FROM rank_queries
                            JOIN labels USING (request_id) ORDER BY request_id""").fetchall()
        qids, users, truth = zip(*records)
        targets = list(map(set, truth))
        als, checked = check_lists(db, archive, list(qids))
        print("Проверено пар из двух источников ALS", checked)
        rows = sorted(sources(db, evaluation=True, knn_features=True), key=lambda row: row[0])
        ensure(tuple(q for q, _ in rows) == qids, "Нарушено соответствие запросов и меток")
        for j, (_, pools) in enumerate(rows):
            for name, candidates in als.items():
                pools[name] = candidates[j]
        store = FeatureStore(db)
    table, signals, paired = comparison(rows, targets, users, store, model)
    ref = pd.read_csv(train / "metrics_26.csv")
    expected = [ref.iloc[0].recall100, ref.iloc[0].ndcg10, ref[ref.trees == 220].ndcg10.item()]
    actual = table.loc[0, ["recall100", "ndcg10", "catboost_ndcg10"]].to_numpy(float)
    ensure(np.allclose(actual, expected, rtol=0, atol=1e-10), "Не воспроизвелась исходная модель")
    table.to_csv(out / "metrics_26.csv", index=False)
    results = dict(day=26, total=total, nonempty=len(targets), buyers=len(set(users)),
                   model_sha256=plan["model_sha256"], trees=plan["trees"], features=len(plan["features"]),
                   targets=sum(map(len, targets)), checked=checked, standalone=signals, paired=paired,
                   fit=info, compare_seconds=perf_counter()-start, peak_mib=memory_mib())
    (out / "results_26.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Исходные метрики совпали. Результаты сохранены в", out)

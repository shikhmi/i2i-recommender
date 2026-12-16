"""Два источника на одной матрице Implicit ALS внутри микрокатегории и региона."""
import resource
import sys
from collections import defaultdict
from time import perf_counter

import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from src.eda import ROOT, checksum

SQL = ROOT / "sql" / "als" / "interactions.sql"
PARAMS = dict(factors=32, iterations=10, regularization=0.1, alpha=1.0,
              random_state=42, num_threads=1, use_cg=True)
SOURCES = ("als_user", "als_item")


def memory_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                 (1024 ** 2 if sys.platform == "darwin" else 1024), 1)


def fingerprints(data):
    return {name: checksum(data / name) for name in ("catalog.parquet", "history.parquet")}


def top_ids(items, scores, banned, k=100):
    """Массив items отсортирован. На границе топа при равенстве берём меньшие ID."""
    scores = scores.copy()
    scores[banned] = -np.inf
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) > k:
        threshold = np.partition(scores[valid], -k)[-k]
        above = valid[scores[valid] > threshold]
        tied = valid[scores[valid] == threshold]
        valid = np.concatenate((above, tied[:k - len(above)]))
    order = np.lexsort((items[valid], -scores[valid]))
    return items[valid[order]]


def matrix(rows, segment):
    """Переходим от знаковых идентификаторов к плотным индексам только внутри группы."""
    users, u = np.unique(rows["user_id"][segment], return_inverse=True)
    items, i = np.unique(rows["item_id"][segment], return_inverse=True)
    values = rows["confidence"][segment]
    data = csr_matrix((values, (u, i)), shape=(len(users), len(items)), dtype=np.float32)
    data.sort_indices()
    return users, items, data


def segments(rows):
    cats = rows["microcat_id"]
    regions = rows["region_id"]
    if not len(cats):
        return
    changes = (cats[1:] != cats[:-1]) | (regions[1:] != regions[:-1])
    start = 0
    for stop in np.append(np.flatnonzero(changes) + 1, len(cats)):
        yield (int(cats[start]), int(regions[start])), slice(start, stop)
        start = stop


def score_requests(users, items, model, requests):
    """Считаем точные оценки внутри сегмента, без матрицы всех пар."""
    factors = model.item_factors
    norms = np.linalg.norm(factors, axis=1)
    normalized = factors / np.where(norms > 0, norms, 1)[:, None]
    for qid, user, anchor, contacts in requests:
        u = np.searchsorted(users, user)
        a = np.searchsorted(items, anchor)
        if u == len(users) or users[u] != user or a == len(items) or items[a] != anchor:
            raise ValueError("Якорный просмотр отсутствует в недельной матрице текущего среза")
        banned = np.zeros(len(items), dtype=bool)
        banned[a] = True
        if contacts:
            # Контакт мог быть за пределами недельной матрицы или в другом сегменте.
            contacts = np.asarray(contacts)
            indices = np.searchsorted(items, contacts)
            inside = indices < len(items)
            indices = indices[inside]
            matches = items[indices] == contacts[inside]
            banned[indices[matches]] = True
        user_scores = factors @ model.user_factors[u]
        item_scores = normalized @ normalized[a]
        yield qid, user_scores, item_scores, banned


def recommend(users, items, model, requests):
    for qid, personal, similar, banned in score_requests(users, items, model, requests):
        yield qid, top_ids(items, personal, banned), top_ids(items, similar, banned)


def retrieve(rows, requests, *, candidates=None):
    """Возвращаем списки ALS и, при заданной сотне, оценки каждого её объекта."""
    by_segment = defaultdict(list)
    for qid, user, anchor, cat, region, blocked in requests:
        by_segment[cat, region].append((qid, user, anchor, blocked))

    predictions = {}
    stats = dict(segments=0, item_vectors=0, user_vectors=0, interactions=0,
                 fit_seconds=0.0, search_seconds=0.0, max_items=0)
    with threadpool_limits(limits=1):
        for key, segment in segments(rows):
            if key not in by_segment:
                continue
            users, items, data = matrix(rows, segment)
            model = AlternatingLeastSquares(**PARAMS)
            start = perf_counter()
            model.fit(data, show_progress=False)
            stats["fit_seconds"] += perf_counter() - start
            if not np.isfinite(model.item_factors).all() or not np.isfinite(model.user_factors).all():
                raise ValueError("В ALS получены некорректные векторы")
            start = perf_counter()
            for qid, personal, similar, banned in score_requests(users, items, model, by_segment[key]):
                lists = (top_ids(items, personal, banned), top_ids(items, similar, banned))
                if candidates is None:
                    predictions[qid] = lists
                else:
                    features = candidate_features(candidates[qid], items, personal, similar, lists)
                    predictions[qid] = (*lists, features)
            stats["search_seconds"] += perf_counter() - start
            stats["segments"] += 1
            stats["item_vectors"] += len(items)
            stats["user_vectors"] += len(users)
            stats["interactions"] += data.nnz
            stats["max_items"] = max(stats["max_items"], len(items))
            if stats["segments"] % 100 == 0:
                print(f"  Сегментов {stats['segments']}/{len(by_segment)}, запросов {len(predictions)}")
    if len(predictions) != len(requests):
        raise ValueError("Не удалось построить выдачу для всех запросов")
    return predictions, stats


ALS_FEATURES = ("als_user_score", "als_anchor_similarity", "als_user_rank",
                "als_item_rank", "als_has_embedding")


def candidate_features(candidates, items, personal, similar, lists):
    """Значения идут в порядке исходной сотни. Баллы доступны даже вне топ-100 ALS."""
    result = np.zeros((len(candidates), len(ALS_FEATURES)), dtype=np.float32)
    result[:, 2:4] = 101
    # В items входят только объявления с событиями за неделю. ID могут быть отрицательными.
    idx = np.searchsorted(items, candidates)
    inside = np.flatnonzero(idx < len(items))
    seen = inside[items[idx[inside]] == candidates[inside]]
    result[seen, 0] = personal[idx[seen]]
    result[seen, 1] = similar[idx[seen]]
    result[seen, 4] = 1
    for column, ids in enumerate(lists, 2):
        ranks = {item: i for i, item in enumerate(ids, 1)}
        result[:, column] = [ranks.get(item, 101) for item in candidates]
    return result

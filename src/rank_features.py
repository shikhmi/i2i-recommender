"""Признаки для уже отобранных кандидатов. Все времена в минутах до отсечения."""

from dataclasses import dataclass
from itertools import chain, islice

import numpy as np
import pandas as pd

from .eda import ROOT
from .retrieval import NAMES, contributions, fuse, sources

SQL = ROOT / "sql" / "ranking"
POINTS = contributions("personal")
ABSENT = 101  # позиции начинаются с 1, длина каждого источника не больше 100
BATCH_SIZE = 2048
KNN_FEATURES = ("rank_knn", "knn_score", "knn_buyers", "knn_writers", "knn_max_affinity")


@dataclass
class Batch:
    qids: list
    sizes: np.ndarray
    items: np.ndarray
    x: pd.DataFrame

    def groups(self):
        start = 0
        for qid, n in zip(self.qids, self.sizes):
            yield qid, slice(start, start + n)
            start += n


def source_features(rows, points=None):
    """UserKNN меняет состав и rrf_rank. Пять рангов и sources сохраняют смысл при обучении."""
    points = POINTS if points is None else points
    qids, ordered = [], []
    ranks = {name: [] for name in NAMES}
    for qid, pools in rows:
        ids = fuse(pools, points)
        qids.append(qid)
        ordered.append(ids)
        for name in NAMES:
            position = {item: i for i, item in enumerate(pools[name], start=1)}
            ranks[name].extend(position.get(item, ABSENT) for item in ids)

    sizes = np.array([len(ids) for ids in ordered], dtype=np.int32)
    items = np.fromiter(chain.from_iterable(ordered), dtype=np.int64)
    x = pd.DataFrame({f"rank_{name}": np.asarray(col, dtype=np.float32) for name, col in ranks.items()})
    x["sources"] = (x < ABSENT).sum(axis=1)
    x["rrf_rank"] = np.arange(len(items)) + 1 - np.repeat(sizes.cumsum() - sizes, sizes)
    x["n_history"] = np.repeat([len(p["history"]) for _, p in rows], sizes)
    return Batch(qids, sizes, items, x)


class FeatureStore:
    """Справочники одного среза. Повторный JOIN с логом на каждый батч не нужен."""

    def __init__(self, db):
        queries = db.sql("""
            SELECT request_id, user_id, location_id,
                   ((getvariable('cut') - anchor_us) / 60000000)::FLOAT AS anchor_age_min
            FROM rank_queries
        """).df()
        self.queries = queries.set_index("request_id", verify_integrity=True)
        if (self.queries.anchor_age_min <= 0).any():
            raise ValueError("Якорь должен быть строго раньше отсечения")
        self.history = db.sql((SQL / "interactions.sql").read_text(encoding="utf-8")).df()
        self.history.set_index(["user_id", "item_id"], inplace=True)
        self.week = db.sql((SQL / "items.sql").read_text(encoding="utf-8")).df()
        self.week.set_index("item_id", inplace=True)
        self.locations = db.sql("SELECT item_id, location_id FROM active").df()
        self.locations.set_index("item_id", inplace=True)

    def enrich(self, batch):
        x, ids = batch.x, batch.items
        q = self.queries.loc[batch.qids]
        x["anchor_age_min"] = np.repeat(q.anchor_age_min.to_numpy(), batch.sizes)
        # Согласуем типы ключей. Иначе pandas может приводить к int64 весь каталог на каждом батче.
        loc_keys = pd.Index(ids, dtype=self.locations.index.dtype)
        loc = self.locations.location_id.reindex(loc_keys).reset_index(drop=True)
        anchor_loc = q.location_id.repeat(batch.sizes).reset_index(drop=True)
        x["same_location"] = loc.eq(anchor_loc).fillna(False)
        week_keys = pd.Index(ids, dtype=self.week.index.dtype)
        week = self.week.reindex(week_keys).reset_index(drop=True)
        # У холодных объектов счётчики нулевые. Для неизвестной давности выделено -1.
        x["item_age_min"] = week.pop("item_age_min").fillna(-1)
        x[week.columns] = week.fillna(0)
        x["msg_rate"] = x.buyers_7d / (x.viewers_7d + 20)
        x["fav_rate"] = x.savers_7d / (x.viewers_7d + 20)
        x["recent_share"] = x.viewers_1d / (1 + x.viewers_7d)

        # Ищем в индексе только объекты из источника history.
        seen = np.flatnonzero(x.rank_history.to_numpy() < ABSENT)
        users = np.repeat(q.user_id.to_numpy(), batch.sizes)
        keys = pd.MultiIndex.from_arrays([users[seen], ids[seen]], names=["user_id", "item_id"])
        personal = self.history.reindex(keys)
        if personal.my_views.isna().any():
            raise ValueError("Потеряна пара из истории")
        for name in personal:
            default = -1 if name.endswith("_min") else 0
            values = np.full(len(x), default, dtype=np.float32)
            values[seen] = personal[name].fillna(default)
            x[name] = values
        x["touch_gap_min"] = np.where(
            x.touch_age_min < 0, -1, (x.touch_age_min - x.anchor_age_min).abs()
        )
        batch.x = x.astype(np.float32)
        return batch


def add_knn_features(batch, rows):
    """Переставляем признаки из порядка соседей в общий порядок RRF."""
    values = np.zeros((len(batch.items), len(KNN_FEATURES)), dtype=np.float32)
    values[:, 0] = ABSENT
    for (qid, pools), (batch_qid, group) in zip(rows, batch.groups(), strict=True):
        if qid != batch_qid:
            raise ValueError("Порядок запросов в признаках соседей изменился")
        # Один объект может попасть в общую сотню через любой источник.
        signals = zip(pools["knn"], *pools["knn_stats"], strict=True)
        positions = {}
        for rank, (item, points, buyers, writers, closest) in enumerate(signals, start=1):
            positions[item] = (rank, points, buyers, writers, closest)
        for j in range(group.start, group.stop):
            hit = positions.get(batch.items[j])
            if hit is not None:
                values[j] = hit
    for i, name in enumerate(KNN_FEATURES):
        batch.x[name] = values[:, i]


def batches(db, evaluation=False, batch_size=BATCH_SIZE, *, recipe="personal", knn_features=None):
    """В обучении и оценке экономим память на запросах с заведомо нулевой метрикой."""
    subset = "SEMI JOIN labels USING (request_id)" if evaluation else ""
    db.execute("CREATE OR REPLACE TEMP VIEW rank_queries AS FROM queries " + subset)
    store = FeatureStore(db)
    points = contributions(recipe)
    if knn_features is None:
        knn_features = "knn" in points
    stream = sources(db, evaluation=evaluation, include_knn="knn" in points,
                     knn_features=knn_features)
    # Воспроизводимый порядок групп при обучении. На прогнозе сортируем только итоговый CSV.
    if evaluation:
        stream = iter(sorted(stream, key=lambda row: row[0]))
    while rows := list(islice(stream, batch_size)):
        batch = store.enrich(source_features(rows, points))
        if knn_features:
            add_knn_features(batch, rows)
        yield batch

"""Источники используют только события до отсечения. Каждый срез получает своё подключение."""
from time import perf_counter

from .eda import ROOT, DAY

SQL = ROOT / "sql/candidates"


def prepare(db, day):
    if day not in range(2, 30):
        raise ValueError("Целевой день должен быть от 2 до 29")
    db.execute("SET VARIABLE target_day = ?", [day])
    db.execute("SET VARIABLE cut = ?", [(day - 29) * DAY])
    db.execute("""
        CREATE TEMP VIEW active AS SELECT * FROM catalog WHERE region_id IS NOT NULL;
        CREATE TEMP VIEW past AS
        SELECT user_id, item_id, event_type, event_time_offset_us AS t
        FROM history WHERE event_time_offset_us < getvariable('cut');
        CREATE TEMP VIEW week_events AS
        SELECT * FROM past WHERE t >= getvariable('cut') - 7 * getvariable('day_us');
    """)
    if day == 29:
        query = """
            SELECT request_id, user_id, item_id AS anchor, anchor_view_offset_us AS anchor_us,
                   microcat_id, region_id, location_id
            FROM requests_extra q JOIN active a ON q.anchor_item_id = a.item_id
        """
    else:
        query = (SQL / "requests.sql").read_text(encoding="utf-8")
    db.execute("CREATE TEMP TABLE queries AS " + query)


def build(db):
    for name in ("personal", "popularity", "links"):
        start = perf_counter()
        if name == "popularity":
            maximum = db.sql("""
                SELECT coalesce(max(n), 0) FROM (
                    SELECT count(*) AS n FROM blocked GROUP BY user_id
                )
            """).fetchone()[0]
            db.execute("SET VARIABLE reserve = ?", [101 + maximum])
        db.execute((SQL / f"{name}.sql").read_text(encoding="utf-8"))
        print(f"  {name}: {perf_counter() - start:.1f} s", flush=True)


KNN_BATCH_SIZE = 8192


def build_user_knn(db, batch_size=KNN_BATCH_SIZE):
    """Общий индекс по неделе и ограниченные по памяти расчёты соседей."""
    if batch_size < 1:
        raise ValueError("Размер пакета UserKNN должен быть положительным")
    start = perf_counter()
    db.execute("""
        CREATE TEMP TABLE knn_requests AS
        SELECT (row_number() OVER (ORDER BY request_id) - 1)::INT AS qnum,
               request_id, user_id, anchor, microcat_id, region_id
        FROM source_queries
    """)
    total = db.sql("SELECT count(*) FROM knn_requests").fetchone()[0]
    db.execute((SQL / "user_knn.sql").read_text(encoding="utf-8"))
    query = (SQL / "user_knn_batch.sql").read_text(encoding="utf-8")
    for offset in range(0, total, batch_size):
        db.execute("SET VARIABLE knn_start = ?", [offset])
        db.execute("SET VARIABLE knn_end = ?", [offset + batch_size])
        db.execute(query)
        if total > batch_size * 3 and (offset // batch_size + 1) % 5 == 0:
            print(f"  UserKNN {min(offset + batch_size, total)}/{total}", flush=True)
    db.execute("DROP TABLE knn_seeds; DROP TABLE knn_history; DROP TABLE knn_requests")
    print(f"  UserKNN: {perf_counter() - start:.1f} s", flush=True)


def sources(db, evaluation=False, *, include_knn=True, knn_batch_size=KNN_BATCH_SIZE, knn_features=False):
    """На валидации пропускаем только запросы без целей. На тесте берём все."""
    if knn_features and not include_knn:
        raise ValueError("Для признаков соседей нужен источник UserKNN")
    db.execute("SET VARIABLE knn_features = ?", [knn_features])
    subset = "SEMI JOIN labels USING (request_id)" if evaluation else ""
    db.execute("CREATE OR REPLACE TEMP VIEW source_queries AS FROM queries " + subset)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE knn_top AS
        SELECT request_id, []::BIGINT[] AS ids, []::FLOAT[] AS scores,
               []::UTINYINT[] AS buyers, []::UTINYINT[] AS writers, []::FLOAT[] AS closest
        FROM queries WHERE false
    """)
    if include_knn:
        build_user_knn(db, knn_batch_size)
    regional, views = {}, {}
    for cat, region, ids, baseline in db.sql("FROM regional_top").fetchall():
        regional[cat, region] = ids
        views[cat, region] = baseline
    local = {(c, r, l): ids for c, r, l, ids in db.sql("FROM local_top").fetchall()}
    rows = db.execute("""
        WITH exclusions AS (
            SELECT user_id, list(item_id) AS banned FROM blocked GROUP BY user_id
        )
        SELECT request_id, anchor, microcat_id, region_id, location_id, banned,
               p.ids, n.vv_ids, n.vm_ids, k.ids, k.scores, k.buyers, k.writers, k.closest
        FROM source_queries
        LEFT JOIN exclusions USING (user_id)
        LEFT JOIN personal p USING (request_id)
        LEFT JOIN neighbors n USING (anchor)
        LEFT JOIN knn_top k USING (request_id)
    """)
    while batch := rows.fetchmany(2048):
        for qid, anchor, cat, region, location, blocked, history, vv, vm, knn, *signals in batch:
            exclude = set(blocked or ())
            exclude.add(anchor)
            group = (cat, region)
            pools = {
                "region": regional[group],
                "local": local.get((cat, region, location), ()),
                "history": history or (),
                "vv": vv or (),
                "vm": vm or (),
            }
            if include_knn:
                pools["knn"] = knn or ()
            if evaluation:
                pools["popular"] = views[group]
            filtered = {name: allowed(ids, exclude) for name, ids in pools.items()}
            if knn_features:
                # Здесь порядок сигналов совпадает с ids из SQL, до объединения RRF.
                filtered["knn_stats"] = tuple(column or () for column in signals)
            yield qid, filtered


def allowed(ids, exclude, k=100):
    """Пулы уже уникальны, отсортированы и ограничены группой."""
    result = []
    for item in ids:
        if item not in exclude:
            result.append(item)
            if len(result) == k:
                break
    return result


# Пять исходных позиций входят в 23 признака уже обученной модели.
NAMES = ("region", "local", "history", "vv", "vm")
ALL_SOURCES = (*NAMES, "knn")
DEFAULT_RECIPE = "personal_knn"
RECIPES = {
    "equal":        (20, (1, 1, 1, 1, 1, 0)),
    "weighted":     (8, (0.35, 0.65, 3.5, 1.4, 0.8, 0)),
    "personal":     (4, (0.25, 0.5, 5, 1, 0.6, 0)),
    "personal_knn": (4, (0.25, 0.5, 5, 1, 0.6, 2.4)),
    "no_history":   (8, (0.35, 0.65, 0, 1.4, 0.8, 0)),
    "no_links":     (8, (0.35, 0.65, 3.5, 0, 0, 0)),
}


def contributions(recipe):
    """Предвычисляем вклад позиции в weighted Reciprocal Rank Fusion."""
    k, weights = RECIPES[recipe]
    return {name: [w / (k + rank) for rank in range(1, 101)]
            for name, w in zip(ALL_SOURCES, weights, strict=True) if w > 0}


def fuse(pools, points, k=100):
    scores = {}
    for name, values in points.items():
        for item, value in zip(pools[name], values):
            scores[item] = scores.get(item, 0.0) + value
    # Стабильная сортировка. При равенстве баллов выигрывает первое появление
    # в фиксированном порядке ALL_SOURCES, затем исходный ранг.
    return sorted(scores, key=scores.get, reverse=True)[:k]

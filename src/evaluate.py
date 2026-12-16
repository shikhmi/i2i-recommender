"""Оценка кандидатов на одном историческом срезе."""
import csv
from math import fsum

from .metrics import ndcg_at_k, recall_at_k
from .retrieval import RECIPES, contributions, sources, fuse


def make_labels(db):
    """Единственное место, где читаются будущие сообщения."""
    db.execute("""
        CREATE TEMP TABLE labels AS
        WITH contacted AS (
            SELECT DISTINCT user_id, item_id
            FROM history ANTI JOIN blocked USING (user_id, item_id)
            WHERE event_type = 'first_text_message'
              AND event_time_offset_us >= getvariable('cut')
              AND event_time_offset_us < getvariable('cut') + getvariable('day_us')
        )
        SELECT request_id, list(item_id ORDER BY item_id) AS relevant
        FROM contacted JOIN active USING (item_id)
        JOIN queries USING (user_id, microcat_id, region_id)
        WHERE item_id <> anchor
        GROUP BY request_id
    """)


def evaluate(db, out, day):
    make_labels(db)
    total = db.sql("SELECT count(*) FROM queries").fetchone()[0]
    truth = dict(db.sql("FROM labels").fetchall())
    positives = len(truth)
    pairs = sum(map(len, truth.values()))
    print(f"Запросы: {total}, непустые: {positives}, цели: {pairs}", flush=True)
    if not positives:
        raise ValueError("Нет запросов с целями")
    methods = {name: contributions(name) for name in RECIPES}
    stats, details = {}, []
    # Оценки на пустых целях всегда равны нулю. Непустые запросы с промахом
    # остаются в расчёте, даже если источник не вернул ни одного кандидата.
    for qid, pools in sources(db, evaluation=True):
        relevant = truth[qid]
        outputs = dict(pools)
        for name, points in methods.items():
            outputs[name] = fuse(pools, points)
        for name, ids in outputs.items():
            row = (recall_at_k(relevant, ids), ndcg_at_k(relevant, ids), len(ids))
            stats.setdefault(name, []).append(row)
        if len(details) < 20 or qid < details[-1][0]:
            details.append((qid, relevant, outputs))
            details = sorted(details, key=lambda x: x[0])[:20]

    metrics = []
    for name, records in stats.items():
        if len(records) != positives:
            raise ValueError(f"Число оценок не совпало для {name}")
        recall, ndcg, sizes = map(fsum, zip(*records))
        metrics.append(dict(day=day, method=name, requests=total, nonempty=positives, pairs=pairs,
                            recall100=round(recall / positives, 10),
                            ndcg10=round(ndcg / positives, 10),
                            recall100_all=round(recall / total, 10),
                            ndcg10_all=round(ndcg / total, 10),
                            avg_count=round(sizes / positives, 3)))
    metrics.sort(key=lambda r: (-r['ndcg10'], -r['recall100'], r['method']))
    # Выбираем среди гибридов с историей и i2i. Остальные служат для сравнения.
    winner = next(r['method'] for r in metrics if r['method'] in ('equal', 'personal', 'personal_knn', 'weighted'))
    with (out / f"metrics_{day}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    with (out / f"examples_{day}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(['request_id', 'method', 'relevant', 'top100'])
        for qid, relevant, outputs in details:
            for name, ids in outputs.items():
                writer.writerow([qid, name, ' '.join(map(str, relevant)), ' '.join(map(str, ids))])
    for r in metrics:
        print(f"{r['method']:12} Recall@100 {r['recall100']:.6f}  NDCG@10 {r['ndcg10']:.6f}")
    print("Лучший полный гибрид:", winner, flush=True)
    return winner

-- Номер запроса нужен только для экономии памяти при соединениях.
-- Суммируем целые баллы, чтобы порядок суммирования не менял ранги.
INSERT INTO knn_top
WITH batch AS (
    SELECT * FROM knn_requests
    WHERE qnum >= getvariable('knn_start') AND qnum < getvariable('knn_end')
), matches AS (
    SELECT s.qnum, h.user_id, sum(s.points) / sqrt(10 + max(h.activity)) AS affinity
    FROM knn_seeds s JOIN knn_history h USING (item_id)
    WHERE s.qnum >= getvariable('knn_start') AND s.qnum < getvariable('knn_end')
      AND h.user_id <> s.user_id
    GROUP BY s.qnum, h.user_id
), nearest AS (
    SELECT * FROM matches
    QUALIFY row_number() OVER (PARTITION BY qnum ORDER BY affinity DESC, user_id) <= 80
), votes AS (
    SELECT q.qnum, h.item_id,
           -- В knn_history одна строка на пару покупатель–объявление.
           count(*)::UTINYINT AS supporters,
           count(*) FILTER (h.strength = 3)::UTINYINT AS writers,
           (max(n.affinity) / 1000000)::FLOAT AS closest,
           -- Вес действия уменьшается вдвое за три дня.
           sum(round(1000 * n.affinity * h.strength *
               pow(2, (h.last_t - getvariable('cut')) / (3 * getvariable('day_us'))))::BIGINT) AS score
    FROM nearest n JOIN batch q USING (qnum)
    JOIN knn_history h ON h.user_id = n.user_id
                      AND h.microcat_id = q.microcat_id AND h.region_id = q.region_id
    ANTI JOIN blocked b ON b.user_id = q.user_id AND b.item_id = h.item_id
    WHERE h.item_id <> q.anchor
    GROUP BY q.qnum, h.item_id
), ranked AS (
    -- Упорядочиваем целые баллы один раз для всех признаков.
    SELECT qnum, list(struct_pack(id := item_id, points := score, buyers := supporters,
                                    writers := writers, closest := closest)
                      ORDER BY score DESC, item_id)[:100] AS hits
    FROM votes GROUP BY qnum
)
SELECT request_id, [h.id FOR h IN hits],
       -- Обратное масштабирование после целочисленного суммирования.
       CASE WHEN getvariable('knn_features') THEN [(h.points / 1e9)::FLOAT FOR h IN hits] END,
       CASE WHEN getvariable('knn_features') THEN [h.buyers FOR h IN hits] END,
       CASE WHEN getvariable('knn_features') THEN [h.writers FOR h IN hits] END,
       CASE WHEN getvariable('knn_features') THEN [h.closest FOR h IN hits] END
FROM ranked JOIN batch USING (qnum);

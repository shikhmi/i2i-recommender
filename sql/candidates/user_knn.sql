-- Общий индекс для всех покупателей. Считаем широту интересов до отсечения
-- длинных историй. В поиск берём до 60 последних объектов в каждом сегменте.
CREATE TEMP TABLE knn_history AS
WITH actions AS (
    SELECT user_id, item_id, max(t) AS last_t,
           max(CASE event_type WHEN 'first_text_message' THEN 3
                               WHEN 'favorite' THEN 2 ELSE 1 END) AS strength
    FROM week_events
    GROUP BY user_id, item_id
)
SELECT user_id, item_id, microcat_id, region_id, last_t, strength,
       count(*) OVER segment AS activity
FROM actions JOIN active USING (item_id)
WINDOW segment AS (PARTITION BY user_id, microcat_id, region_id)
QUALIFY row_number() OVER (segment ORDER BY last_t DESC, item_id DESC) <= 60;

-- Сообщения тоже говорят об интересе. Запрет на показ применим к результату.
-- Аудитория каждого объекта считается по общему индексу, до разбивки на части.
CREATE TEMP TABLE knn_seeds AS
WITH recent AS (
    SELECT q.qnum, q.user_id, h.item_id,
           CASE WHEN h.item_id = q.anchor THEN 2.0 ELSE 1.0 END AS weight
    FROM knn_requests q JOIN knn_history h USING (user_id, microcat_id, region_id)
    QUALIFY row_number() OVER (
        PARTITION BY q.qnum
        ORDER BY (h.item_id = q.anchor) DESC, h.last_t DESC, h.item_id DESC
    ) <= 8
), audience AS (
    SELECT item_id, count(*) AS buyers
    FROM knn_history SEMI JOIN recent USING (item_id)
    GROUP BY item_id
)
SELECT qnum, user_id, item_id, round(1000000 * weight / sqrt(10 + buyers))::BIGINT AS points
FROM recent JOIN audience USING (item_id);

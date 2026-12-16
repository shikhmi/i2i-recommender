-- Контакт исключает пару покупатель–объявление за всю доступную историю.
CREATE TEMP TABLE blocked AS
SELECT DISTINCT user_id, item_id
FROM past WHERE event_type = 'first_text_message';

-- Сначала сворачиваем лог до пар покупатель–объявление. Отдельный запрос
-- освобождает память хеш-агрегации до соединения с большим каталогом.
CREATE TEMP TABLE personal_interactions AS
SELECT user_id, item_id, max(t) AS last_touch,
       max(t) FILTER (event_type = 'favorite') AS last_fav,
       count(*) FILTER (event_type = 'view') AS views
FROM past SEMI JOIN queries USING (user_id)
WHERE event_type IN ('view', 'favorite')
GROUP BY user_id, item_id;

CREATE TEMP TABLE personal AS
WITH scores AS (
    SELECT q.request_id, i.item_id,
           -- Вклад последнего касания падает вдвое за 2 дня, избранного за 7 дней.
           (1 + ln(1 + i.views)) * pow(2, (i.last_touch - getvariable('cut')) / (2 * getvariable('day_us')))
           + coalesce(3 * pow(2, (i.last_fav - getvariable('cut')) / (7 * getvariable('day_us'))), 0)
           AS score
    FROM personal_interactions i JOIN active USING (item_id)
    JOIN queries q USING (user_id, microcat_id, region_id)
    ANTI JOIN blocked USING (user_id, item_id)
    WHERE i.item_id <> q.anchor
)
SELECT request_id, list(item_id ORDER BY score DESC, item_id) AS ids
FROM scores GROUP BY request_id;

DROP TABLE personal_interactions;

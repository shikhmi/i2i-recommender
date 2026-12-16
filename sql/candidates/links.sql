-- Фиксированные шестичасовые окна, в каждом до 20 различных объявлений
-- для одной тройки покупатель–микрокатегория–регион.
CREATE TEMP TABLE sessions AS
WITH events AS (
    SELECT user_id, item_id,
           (getvariable('cut') - 1 - t) // (getvariable('day_us') // 4) AS bucket,
           min(t) FILTER (event_type='view') AS first_view,
           max(t) FILTER (event_type='first_text_message') AS msg,
           max(t) AS last_t
    FROM week_events
    WHERE event_type IN ('view','first_text_message')
    GROUP BY user_id, item_id, bucket
)
SELECT user_id, item_id, microcat_id, region_id, bucket, first_view, msg
FROM events JOIN active USING (item_id)
QUALIFY row_number() OVER (
    PARTITION BY user_id, microcat_id, region_id, bucket
    ORDER BY last_t DESC, item_id DESC
) <= 20;

-- Одно наблюдение пары на блок. Для перехода к контакту важен строгий порядок.
CREATE TEMP TABLE neighbors AS
WITH seeds AS (
    SELECT * FROM sessions SEMI JOIN queries q ON sessions.item_id = q.anchor
    WHERE first_view IS NOT NULL
), edges AS (
    SELECT s.item_id AS anchor, b.item_id,
           count(*) FILTER (b.first_view IS NOT NULL) AS vv,
           count(*) FILTER (b.msg > s.first_view) AS vm
    FROM seeds s JOIN sessions b USING (user_id, microcat_id, region_id, bucket)
    WHERE s.item_id <> b.item_id
    GROUP BY s.item_id, b.item_id
), ranks AS (
    SELECT anchor, item_id, vv, vm,
           row_number() OVER (PARTITION BY anchor ORDER BY vv / sqrt(20 + viewers) DESC, item_id) AS vpos,
           row_number() OVER (PARTITION BY anchor ORDER BY vm / sqrt(20 + viewers) DESC, item_id) AS mpos
    FROM edges JOIN popularity USING (item_id)
)
SELECT anchor,
       list(item_id ORDER BY vpos) FILTER (vv > 0 AND vpos <= 125) AS vv_ids,
       list(item_id ORDER BY mpos) FILTER (vm > 0 AND mpos <= 125) AS vm_ids
FROM ranks WHERE vpos <= 125 OR (vm > 0 AND mpos <= 125)
GROUP BY anchor;
DROP TABLE sessions;
DROP TABLE popularity;

-- Обе группы нужны только для EDA. Объединение с будущими целями
-- недопустимо использовать для генерации рекомендаций.
CREATE OR REPLACE TEMP TABLE cohort AS
WITH positives AS (
    SELECT a.day, a.user_id, p.item_id, p.first_us AS message_us
    FROM previous_contacts p
    JOIN catalog c USING (item_id)
    JOIN anchors a USING (user_id, microcat_id, region_id)
    WHERE a.day < 28 AND a.anchor <> p.item_id
      AND p.first_us >= a.cut_us AND p.first_us < a.cut_us + getvariable('day_us')
), alternatives_6h AS (
    SELECT r.day, r.user_id, r.item_id
    FROM recent r JOIN anchors a USING (day, user_id, microcat_id, region_id)
    LEFT JOIN previous_contacts p USING (user_id, item_id)
    WHERE r.day < 28 AND r.item_id <> a.anchor
      AND (p.first_us IS NULL OR p.first_us >= a.cut_us)
)
-- В каждой группе ключ уникален. FULL JOIN сохраняет и контакты без
-- прошлых просмотров, и просмотры без будущего контакта.
SELECT day, user_id, item_id, p.message_us, a.item_id IS NOT NULL AS recent_view
FROM positives p FULL JOIN alternatives_6h a USING (day, user_id, item_id);

CREATE OR REPLACE TEMP TABLE pair_history AS
SELECT k.day, k.user_id, k.item_id, k.message_us, k.recent_view,
       count(*) FILTER (event_type = 'view') AS views,
       count(*) FILTER (event_type = 'favorite') > 0 AS fav,
       max(event_time_offset_us) FILTER (event_type = 'view') AS last_view,
       min(event_time_offset_us) FILTER (event_type = 'view') AS first_view,
       max(event_time_offset_us) FILTER (event_type = 'favorite') AS last_fav
FROM cohort k JOIN folds f USING (day)
LEFT JOIN history h ON k.user_id = h.user_id AND k.item_id = h.item_id
                   AND h.event_time_offset_us < f.cut_us
GROUP BY ALL;
DROP TABLE cohort;

-- Для анализа целей оставляем только пары с контактом в следующие сутки.
CREATE OR REPLACE TEMP TABLE targets AS
WITH contacts AS (
    SELECT * FROM pair_history WHERE message_us IS NOT NULL
)
SELECT a.day, a.cut_us, p.user_id, p.item_id, a.anchor, a.region_id, a.microcat_id,
       a.group_items, a.tied, a.anchor_location = c.location_id AS same_location,
       b.first_seen < a.cut_us AS observed_globally,
       p.views, p.fav, p.last_view, p.first_view, p.last_fav, p.message_us, p.recent_view
FROM contacts p JOIN catalog c USING (item_id)
JOIN anchors a USING (day, user_id, microcat_id, region_id)
JOIN by_item b USING (item_id);

-- В знаменателе все альтернативы, в числителе только контакты.
CREATE OR REPLACE TEMP TABLE result_conversion AS
SELECT day + 1 AS target_day, fav,
       CASE WHEN views = 1 THEN '1' WHEN views = 2 THEN '2' ELSE '3+' END AS view_count,
       count(*) AS alternatives, count(message_us) AS contacts
FROM pair_history WHERE recent_view
GROUP BY ALL;

DROP TABLE pair_history;

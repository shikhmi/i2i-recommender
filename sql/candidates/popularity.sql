-- Один пользователь даёт не более одного голоса каждого типа по объявлению.
CREATE TEMP TABLE popularity AS
WITH user_items AS (
    SELECT item_id, user_id, bool_or(event_type='view') AS viewed,
           bool_or(event_type='favorite') AS fav,
           bool_or(event_type='first_text_message') AS msg, max(t) AS last_t
    FROM week_events GROUP BY item_id, user_id
)
SELECT item_id, count(*) FILTER (viewed) AS viewers,
       sum((viewed::INT + 3 * fav::INT + 5 * msg::INT) *
           CASE WHEN last_t >= getvariable('cut') - getvariable('day_us') THEN 3
                WHEN last_t >= getvariable('cut') - 3 * getvariable('day_us') THEN 2
                ELSE 1 END)::BIGINT AS score
FROM user_items GROUP BY item_id;

CREATE TEMP TABLE local_top AS
WITH ranked AS (
    SELECT microcat_id, region_id, location_id, item_id,
           row_number() OVER (PARTITION BY microcat_id, region_id, location_id
                              ORDER BY score DESC, item_id) AS pos
    FROM popularity JOIN active USING (item_id)
    SEMI JOIN queries USING (microcat_id, region_id, location_id)
)
SELECT microcat_id, region_id, location_id, list(item_id ORDER BY pos) AS ids
FROM ranked WHERE pos <= 125 GROUP BY ALL;

-- Берём запас под прошлые контакты и якорь. Нулевые оценки дают резерв
-- для малых групп, порядок ничьих определяет item_id.
CREATE TEMP TABLE regional_top AS
WITH pool AS (
    SELECT microcat_id, region_id, item_id, coalesce(viewers, 0) AS viewers,
           coalesce(score, 0) AS score
    FROM active LEFT JOIN popularity USING (item_id)
    SEMI JOIN queries USING (microcat_id, region_id)
), ranked AS (
    SELECT *, row_number() OVER (PARTITION BY microcat_id, region_id
                                ORDER BY score DESC, item_id) AS pos,
              row_number() OVER (PARTITION BY microcat_id, region_id
                                ORDER BY viewers DESC, item_id) AS view_pos
    FROM pool
)
SELECT microcat_id, region_id,
       list(item_id ORDER BY pos) FILTER (pos <= getvariable('reserve')) AS ids,
       list(item_id ORDER BY view_pos) FILTER (view_pos <= getvariable('reserve')) AS baseline
FROM ranked WHERE least(pos, view_pos) <= getvariable('reserve') GROUP BY ALL;

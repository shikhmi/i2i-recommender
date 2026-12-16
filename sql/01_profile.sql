-- Во всех окнах левая граница включается, правая исключается.
-- День 1 начинается ровно за 28 суток до общего отсечения.

--аггрегация количества записей и действий по дням
CREATE OR REPLACE TEMP TABLE result_daily AS
SELECT 1 + (event_time_offset_us + 28 * getvariable('day_us')) // getvariable('day_us') AS day,
       count(*) AS events,
       count(*) FILTER (event_type = 'view') AS views,
       count(*) FILTER (event_type = 'favorite') AS favorites,
       count(*) FILTER (event_type = 'first_text_message') AS messages
FROM history
GROUP BY day;

--по клиентам
CREATE OR REPLACE TEMP TABLE by_user AS
SELECT
       user_id,
       count(*) AS n,
       count(DISTINCT item_id) AS items
FROM history
GROUP BY user_id;

-- Нужны и объекты, исчезнувшие из каталога, и активные объекты без событий.
CREATE OR REPLACE TEMP TABLE by_item AS
SELECT
       item_id,
       count(*) AS n,
       min(event_time_offset_us) AS first_seen
FROM history
GROUP BY item_id;

--статистика по распределениям данных (макс, мин, среднее, квантили)
CREATE OR REPLACE TEMP TABLE result_distributions AS
WITH entities AS (
    SELECT
       'events_per_user' AS metric, n
    FROM by_user
    UNION ALL
    SELECT
       'unique_items_per_user', items
    FROM by_user
    UNION ALL
    SELECT
       'events_per_observed_item', n
    FROM by_item
    UNION ALL
    SELECT 'events_per_catalog_item', coalesce(n, 0)
    FROM catalog
    LEFT JOIN by_item USING (item_id)
)
SELECT
       metric,
       count(*) AS entities,
       min(n) AS minimum,
       quantile_disc(n, 0.25) AS p25,
       quantile_disc(n, 0.5) AS median,
       quantile_disc(n, 0.9) AS p90,
       quantile_disc(n, 0.99) AS p99, max(n) AS maximum
FROM entities
GROUP BY metric;

CREATE OR REPLACE TEMP TABLE result_catalog AS
SELECT
       count(*) AS items,
       count(DISTINCT c.item_id) AS distinct_items,
       count(DISTINCT microcat_id) AS microcats,
       count(DISTINCT region_id) AS regions,
       count(DISTINCT location_id) AS locations,
       count(*) FILTER (region_id IS NULL) AS missing_region,
       count(*) FILTER (n IS NULL) AS without_events,
       count(*) FILTER (n IS NOT NULL) AS with_events
FROM catalog c
LEFT JOIN by_item USING (item_id);


--статистика по перетокам между категориями товаром и между регионами для товаров
CREATE OR REPLACE TEMP TABLE result_history AS
SELECT
       count(*) AS events,
       (SELECT count(*) FROM by_user) AS users,
       (SELECT count(*) FROM by_item) AS items,
       (SELECT sum(items) FROM by_user) AS unique_pairs,
       min(event_time_offset_us) AS min_us, max(event_time_offset_us) AS max_us,
       count(*) FILTER (h.region_id IS NULL) AS missing_region,
       count(*) FILTER (c.item_id IS NULL) AS outside_catalog,
       count(*) FILTER (c.item_id IS NOT NULL AND h.microcat_id IS DISTINCT FROM c.microcat_id) AS changed_microcat,
       count(*) FILTER (c.item_id IS NOT NULL AND h.region_id IS DISTINCT FROM c.region_id) AS changed_region,
       count(*) FILTER (c.item_id IS NOT NULL AND h.location_id IS DISTINCT FROM c.location_id) AS changed_location
FROM history h LEFT JOIN catalog c USING (item_id);

-- Сессия здесь не определяется. Смотрим на интервалы, включая события в одну секунду.
CREATE OR REPLACE TEMP TABLE result_gaps AS
WITH gaps AS (
 SELECT event_time_offset_us - lag(event_time_offset_us) OVER
        (PARTITION BY user_id ORDER BY event_time_offset_us) AS gap_us
 FROM history WHERE event_type = 'view'
)
SELECT CASE WHEN gap_us = 0 THEN '1. same second'
            WHEN gap_us < 60 * 1000000 THEN '2. <1 min'
            WHEN gap_us < 600 * 1000000 THEN '3. 1-10 min'
            WHEN gap_us < 1800 * 1000000 THEN '4. 10-30 min'
            WHEN gap_us < 3600::BIGINT * 1000000 THEN '5. 30-60 min'
            ELSE '6. >=1 h' END AS gap, count(*) AS pairs
FROM gaps WHERE gap_us IS NOT NULL GROUP BY gap;

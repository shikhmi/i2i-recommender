-- Единица усреднения важна: пользователь может написать по нескольким объявлениям.
CREATE OR REPLACE TEMP TABLE query_stats AS
SELECT day, user_id, microcat_id, region_id, count(*) AS relevant,
       count(*) FILTER (views > 0) AS seen,
       count(*) FILTER (views > 0 OR fav) AS history_items
FROM targets GROUP BY ALL;

CREATE OR REPLACE TEMP TABLE result_folds AS
WITH macro AS (
    SELECT day, count(*) AS positive_requests,
           round(avg(seen / relevant), 8) AS macro_seen,
           round(avg(least(history_items, 100) / relevant), 8) AS history_ceiling_100,
           round(avg(least(relevant - seen, 100) / relevant), 8) AS unseen_ceiling_100,
           count(*) FILTER (seen = relevant) AS all_seen_requests
    FROM query_stats GROUP BY day
), pairs AS (
    SELECT day, count(*) AS target_pairs,
           count(*) FILTER (views > 0) AS seen,
           count(*) FILTER (views > 1) AS repeated,
           count(*) FILTER (fav) AS favorited,
           count(*) FILTER (recent_view) AS viewed_6h,
           count(*) FILTER (same_location) AS same_location,
           count(*) FILTER (NOT observed_globally) AS first_seen_after_cut,
           count(*) FILTER (tied > 1) AS tied_pairs
    FROM targets GROUP BY day
)
SELECT a.day + 1 AS target_day, a.requests, m.* EXCLUDE(day), p.* EXCLUDE(day)
FROM result_anchors a LEFT JOIN macro m USING (day) LEFT JOIN pairs p USING (day)
WHERE a.day < 28;

CREATE OR REPLACE TEMP TABLE result_categories AS
SELECT microcat_id, count(*) AS requests, count(q.relevant) AS positive_requests,
       coalesce(sum(q.relevant), 0) AS target_pairs, coalesce(sum(q.seen), 0) AS seen
FROM anchors a LEFT JOIN query_stats q USING (day, user_id, microcat_id, region_id)
WHERE a.day < 28 GROUP BY microcat_id;

-- Сегменты основаны на числе разных объектов в той же группе с учётом якоря.
CREATE OR REPLACE TEMP TABLE result_activity AS
SELECT CASE WHEN a.group_items = 1 THEN '1' WHEN a.group_items <= 4 THEN '2-4'
            WHEN a.group_items <= 10 THEN '5-10' ELSE '11+' END AS items_6h,
       count(*) AS requests, count(q.relevant) AS positive_requests,
       coalesce(sum(q.relevant), 0) AS target_pairs, coalesce(sum(q.seen), 0) AS seen
FROM anchors a LEFT JOIN query_stats q USING (day, user_id, microcat_id, region_id)
WHERE a.day < 28 GROUP BY items_6h;

DROP TABLE query_stats;

-- Интервалы до сообщения нужны только для EDA, использовать их как признаки нельзя.
CREATE OR REPLACE TEMP TABLE result_delays AS
WITH delays AS (
    UNPIVOT (
        SELECT message_us - last_view AS last_view,
               message_us - first_view AS first_view,
               message_us - last_fav AS last_favorite
        FROM targets
    ) ON last_view, first_view, last_favorite INTO NAME action VALUE delta
)
SELECT action, count(*) AS pairs, round(quantile_disc(delta, 0.25)/3600000000, 2) AS p25_hours,
       round(quantile_disc(delta, 0.50)/3600000000, 2) AS median_hours,
       round(quantile_disc(delta, 0.90)/3600000000, 2) AS p90_hours
FROM delays GROUP BY action;

CREATE OR REPLACE TEMP TABLE result_recency AS
SELECT CASE WHEN views = 0 THEN '0. no view'
            WHEN recent_view THEN '1. 0-6h'
            WHEN last_view >= cut_us - getvariable('day_us') THEN '2. 6-24h'
            WHEN last_view >= cut_us - 3*getvariable('day_us') THEN '3. 1-3d'
            WHEN last_view >= cut_us - 7*getvariable('day_us') THEN '4. 3-7d'
            ELSE '5. 7d+' END AS last_view_age,
       count(*) AS target_pairs, count(*) FILTER (fav) AS favorited
FROM targets GROUP BY last_view_age;

-- Чувствительность к двум допущениям. Якорь уже наблюдался до границы.
-- Для второго варианта меняется только множество допустимых целей.
CREATE OR REPLACE TEMP TABLE result_sensitivity AS
WITH variants AS (
    SELECT 'snapshot' AS scenario, * FROM targets
    UNION ALL SELECT 'observed_only', * FROM targets WHERE observed_globally
    UNION ALL SELECT 'no_ties', * FROM targets WHERE tied = 1
), per_query AS (
    SELECT scenario, day, user_id, microcat_id, region_id,
           count(*) AS n, count(*) FILTER (views > 0) AS seen
    FROM variants GROUP BY ALL
)
SELECT scenario, day + 1 AS target_day, count(*) AS positive_requests,
       sum(n) AS target_pairs, sum(seen) AS seen, round(avg(seen/n),8) AS macro_seen
FROM per_query GROUP BY scenario, day;

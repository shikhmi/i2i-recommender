-- В момент 0 проверяем восстановление запросов по официальному списку.
-- На прошлых датах воспроизводим тот же механизм без использования таргетов.
CREATE OR REPLACE TEMP TABLE recent AS
WITH views AS (
    SELECT
        user_id,
        item_id,
        event_time_offset_us AS t
    FROM history
    WHERE event_type = 'view'
)
SELECT
    f.day,
    f.cut_us,
    v.user_id,
    v.item_id,
    c.microcat_id,
    c.region_id,
    c.location_id,
    max(v.t) AS last_us
FROM views v
JOIN folds f
    ON v.t >= f.cut_us - getvariable('day_us') // 4
    AND v.t < f.cut_us
JOIN catalog c USING (item_id)
WHERE c.region_id IS NOT NULL
GROUP BY all;

-- В одну секунду возможны разные просмотры.
--Для локального эксперимента при равном времени берём максимальный item_id.
CREATE OR REPLACE TEMP TABLE anchors AS
SELECT
    day,
    cut_us,
    user_id,
    microcat_id,
    region_id, item_id AS anchor,
    location_id AS anchor_location,
    last_us AS anchor_us,
    count(*) OVER grp AS group_items,
    count(*) OVER (PARTITION BY day, user_id, microcat_id, region_id, last_us) AS tied
FROM recent
WINDOW grp AS (PARTITION BY day, user_id, microcat_id, region_id)
QUALIFY row_number() OVER (grp ORDER BY last_us DESC, item_id DESC) = 1;

CREATE OR REPLACE TEMP TABLE result_anchors AS
SELECT
    day,
    count(*) AS requests,
    count(DISTINCT user_id) AS users,
    count(*) FILTER (tied > 1) AS tied_requests,
    count(*) FILTER (group_items = 1) AS only_anchor_in_6h
FROM anchors
GROUP BY day;

-- Остаток пула после исключения якоря и контактов. Если писали по якорю,
-- его нельзя вычитать из размера группы дважды.
CREATE OR REPLACE TEMP TABLE previous_contacts AS
SELECT
    user_id,
    item_id,
    min(event_time_offset_us) AS first_us
FROM history
WHERE event_type = 'first_text_message'
GROUP BY user_id, item_id;

CREATE OR REPLACE TEMP TABLE result_requests AS
WITH official AS (
    SELECT
        'main' AS sample,
        *
    FROM requests
    UNION ALL
    SELECT
        'extra',
        *
    FROM requests_extra
),
sizes AS (
    SELECT
        microcat_id,
        region_id,
        count(*) AS n
    FROM catalog
    GROUP BY ALL
),
written AS (
    SELECT
        user_id,
        microcat_id,
        region_id,
        count(*) AS n_written
    FROM previous_contacts
    JOIN catalog USING (item_id)
    GROUP BY ALL
),
annotated AS (
    SELECT
        q.*,
        c.microcat_id,
        c.region_id,
        a.anchor,
        a.group_items,
        a.tied,
        r.last_us = q.anchor_view_offset_us AND r.last_us = a.anchor_us AS is_last,
        s.n - 1 AS alternatives,
        s.n - 1 - coalesce(w.n_written, 0) + (p.item_id IS NOT NULL)::INT AS eligible
    FROM official q
    LEFT JOIN catalog c ON c.item_id = q.anchor_item_id
    LEFT JOIN sizes s USING (microcat_id, region_id)
    LEFT JOIN written w USING (user_id, microcat_id, region_id)
    LEFT JOIN previous_contacts p ON p.user_id=q.user_id AND p.item_id=q.anchor_item_id
    LEFT JOIN anchors a ON a.day=28 AND a.user_id=q.user_id
                       AND a.region_id=c.region_id AND a.microcat_id=c.microcat_id
    LEFT JOIN recent r ON r.day=28 AND r.user_id=q.user_id AND r.item_id=q.anchor_item_id
)
SELECT
    sample,
    count(*) AS requests,
    count(DISTINCT request_id) AS distinct_requests,
    count(DISTINCT user_id) AS users,
    count(DISTINCT anchor_item_id) AS anchors,
    count(DISTINCT (user_id, microcat_id, region_id)) AS distinct_groups,
    count(*) FILTER (region_id IS NULL) AS no_valid_anchor,
    count(*) FILTER (is_last) AS among_latest,
    count(*) FILTER (is_last AND anchor=anchor_item_id) AS exact_match,
    count(*) FILTER (tied > 1) AS tied_requests,
    count(*) FILTER (group_items=1) AS only_anchor_in_6h,
    min(anchor_view_offset_us) AS earliest_us,
    max(anchor_view_offset_us) AS latest_us,
    min(alternatives) AS min_pool,
    quantile_disc(alternatives, 0.5) AS median_pool,
    quantile_disc(alternatives, 0.9) AS p90_pool,
    max(alternatives) AS max_pool,
    count(*) FILTER (alternatives < 10) AS small_before_contacts,
    count(*) FILTER (eligible < 10) AS small_after_contacts,
    count(*) FILTER (eligible = 0) AS empty_after_contacts
FROM annotated
GROUP BY sample;

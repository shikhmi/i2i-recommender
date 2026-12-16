-- Один голос каждого типа от покупателя за неделю. Время задано относительно T.
WITH actions AS (
    SELECT item_id, user_id,
           bool_or(event_type = 'view') AS viewed,
           bool_or(event_type = 'favorite') AS saved,
           bool_or(event_type = 'first_text_message') AS contacted,
           max(t) FILTER (event_type = 'view') AS last_view,
           max(t) AS last_event
    FROM week_events
    GROUP BY item_id, user_id
)
SELECT item_id,
       count(*) FILTER (viewed)::INT AS viewers_7d,
       count(*) FILTER (saved)::INT AS savers_7d,
       count(*) FILTER (contacted)::INT AS buyers_7d,
       count(*) FILTER (last_view >= getvariable('cut') - getvariable('day_us'))::INT AS viewers_1d,
       ((getvariable('cut') - max(last_event)) / 60000000)::FLOAT AS item_age_min
FROM actions
GROUP BY item_id

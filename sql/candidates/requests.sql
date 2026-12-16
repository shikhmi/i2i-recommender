-- Выбор по последним 6 часам как в EDA. Для совпавших времён берём больший ID.
WITH latest AS (
    SELECT user_id, item_id, microcat_id, region_id, location_id, t
    FROM past JOIN active USING (item_id)
    WHERE event_type = 'view' AND t >= getvariable('cut') - getvariable('day_us') // 4
    QUALIFY row_number() OVER (
        PARTITION BY user_id, microcat_id, region_id ORDER BY t DESC, item_id DESC
    ) = 1
)
SELECT concat('d', getvariable('target_day'), '_', user_id, '_', item_id) AS request_id,
       user_id, item_id AS anchor, t AS anchor_us, microcat_id, region_id, location_id
FROM latest

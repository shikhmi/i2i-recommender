-- week_events задан на [T - 7 суток, T). Даже у покупателей без запросов
-- остаются все действия в этом окне. Снимок каталога тот же, что у UserKNN.
WITH pairs AS (
    SELECT user_id, item_id,
           sum(round(1e6 * CASE event_type
                              WHEN 'view' THEN 1
                              WHEN 'favorite' THEN 3
                              WHEN 'first_text_message' THEN 8
                           END * pow(2, (t - getvariable('cut')) /
                                         (3 * getvariable('day_us'))))::BIGINT) AS weight
    FROM week_events
    GROUP BY user_id, item_id
)
SELECT microcat_id, region_id, user_id, item_id,
       (1 + 4 * ln(1 + weight / 1e6))::FLOAT AS confidence
FROM pairs JOIN active USING (item_id)
ORDER BY microcat_id, region_id, user_id, item_id

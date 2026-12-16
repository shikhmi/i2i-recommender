-- Нужны только пары из первых 100 позиций личной истории. Этот источник
-- уже исключает якорь и все предыдущие контакты с продавцом по объявлению.
WITH wanted AS (
    SELECT user_id, unnest(ids[:100]) AS item_id
    FROM personal JOIN rank_queries USING (request_id)
)
SELECT user_id, item_id,
       count(*) FILTER (event_type = 'view')::INT AS my_views,
       count(*) FILTER (event_type = 'favorite')::INT AS my_favorites,
       ((getvariable('cut') - max(t)) / 60000000)::FLOAT AS touch_age_min,
       ((getvariable('cut') - max(t) FILTER (event_type = 'favorite')) / 60000000)::FLOAT
           AS favorite_age_min
FROM past SEMI JOIN wanted USING (user_id, item_id)
WHERE event_type IN ('view', 'favorite')
GROUP BY user_id, item_id

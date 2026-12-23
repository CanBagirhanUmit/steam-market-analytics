-- Steam market KPIs. Each "-- name:" block is one SELECT, exported by src/run_kpis.py
-- to outputs/app_data/<name>.csv.
--
-- Scope:
--   v_paid_games    all paid games (supply and crowding)
--   v_outcome_games paid games released by 2024-12-31 (reviews and sentiment)
-- Definitions:
--   hit               at least 500 reviews
--   reviews_all_games keeps ambiguous zero-review games as 0, so flops are not dropped
--   list_price_est    estimated CURRENT list price, not the launch price
-- Parameters: :min_reviews (sentiment floor), :sales_per_review (ASSUMPTION, not measured)

-- name: kpi_yearly_market
WITH ranked_all AS (
    SELECT release_year, reviews_all_games AS v,
           ROW_NUMBER() OVER (PARTITION BY release_year ORDER BY reviews_all_games) AS rn,
           COUNT(*) OVER (PARTITION BY release_year) AS c
    FROM v_outcome_games
), median_all AS (
    SELECT release_year, AVG(v) AS median_reviews_all
    FROM ranked_all WHERE rn IN ((c + 1) / 2, (c + 2) / 2) GROUP BY release_year
), ranked_obs AS (
    SELECT release_year, total_reviews AS v,
           ROW_NUMBER() OVER (PARTITION BY release_year ORDER BY total_reviews) AS rn,
           COUNT(*) OVER (PARTITION BY release_year) AS c
    FROM v_outcome_games WHERE review_status = 'observed'
), median_obs AS (
    SELECT release_year, AVG(v) AS median_reviews_observed
    FROM ranked_obs WHERE rn IN ((c + 1) / 2, (c + 2) / 2) GROUP BY release_year
), outcomes AS (
    SELECT release_year,
           AVG(review_status = 'observed') AS review_coverage,
           AVG(review_status = 'potential_true_zero') AS potential_true_zero_share,
           AVG(reviews_all_games >= 50) AS share_50_reviews_lower_bound,
           AVG(CASE WHEN review_status = 'observed' THEN total_reviews >= 50 END)
               AS share_50_reviews_observed,
           AVG(reached_hit) AS hit_share,
           AVG(CASE WHEN total_reviews >= :min_reviews THEN positive_share END)
               AS mean_positive_share
    FROM v_outcome_games GROUP BY release_year
), supply AS (
    SELECT release_year, COUNT(*) AS paid_releases FROM v_paid_games GROUP BY release_year
)
SELECT s.release_year, s.paid_releases,
       a.median_reviews_all, b.median_reviews_observed,
       ROUND(o.review_coverage, 4) AS review_coverage,
       ROUND(o.potential_true_zero_share, 4) AS potential_true_zero_share,
       ROUND(o.share_50_reviews_lower_bound, 4) AS share_50_reviews_lower_bound,
       ROUND(o.share_50_reviews_observed, 4) AS share_50_reviews_observed,
       ROUND(o.hit_share, 4) AS hit_share,
       ROUND(o.mean_positive_share, 4) AS mean_positive_share
FROM supply s
LEFT JOIN outcomes o USING (release_year)
LEFT JOIN median_all a USING (release_year)
LEFT JOIN median_obs b USING (release_year)
ORDER BY s.release_year;

-- name: kpi_price_tiers
WITH base AS (
    SELECT CASE WHEN release_year < 2020 THEN '2015-2019' ELSE '2020-2024' END AS era,
           CASE WHEN list_price_est < 5 THEN '1: under $5'
                WHEN list_price_est < 10 THEN '2: $5-9.99'
                WHEN list_price_est < 15 THEN '3: $10-14.99'
                WHEN list_price_est < 20 THEN '4: $15-19.99'
                WHEN list_price_est < 30 THEN '5: $20-29.99'
                WHEN list_price_est < 50 THEN '6: $30-49.99'
                WHEN list_price_est < 100 THEN '7: $50-99.99'
                -- Mostly $199.99 placeholder-like prices, kept visible but separate.
                ELSE '8: $100+' END AS price_tier,
           reviews_all_games, reached_hit, total_reviews, positive_share
    FROM v_outcome_games WHERE release_year >= 2015
), ranked AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY era, price_tier ORDER BY reviews_all_games) AS rn,
           COUNT(*) OVER (PARTITION BY era, price_tier) AS c
    FROM base
)
SELECT era, price_tier, COUNT(*) AS games,
       AVG(CASE WHEN rn IN ((c + 1) / 2, (c + 2) / 2) THEN reviews_all_games END)
           AS median_reviews_all,
       ROUND(AVG(reached_hit), 4) AS hit_share,
       ROUND(AVG(CASE WHEN total_reviews >= :min_reviews THEN positive_share END), 4)
           AS mean_positive_share
FROM ranked GROUP BY era, price_tier ORDER BY era, price_tier;

-- name: kpi_genre_year
WITH yearly AS (
    SELECT release_year, COUNT(*) AS n FROM v_paid_games GROUP BY release_year
), supply AS (
    SELECT ge.genre, g.release_year, COUNT(*) AS paid_releases
    FROM v_paid_games g JOIN app_genres USING (appid) JOIN genres ge USING (genre_id)
    WHERE g.release_year >= 2015
      AND ge.genre IN ('Action', 'Adventure', 'Casual', 'Indie', 'Massively Multiplayer',
                       'RPG', 'Racing', 'Simulation', 'Sports', 'Strategy')
    GROUP BY ge.genre, g.release_year
), ranked AS (
    SELECT ge.genre, g.release_year, g.reviews_all_games, g.reached_hit,
           g.total_reviews, g.positive_share,
           ROW_NUMBER() OVER (PARTITION BY ge.genre, g.release_year
                              ORDER BY g.reviews_all_games) AS rn,
           COUNT(*) OVER (PARTITION BY ge.genre, g.release_year) AS c
    FROM v_outcome_games g JOIN app_genres USING (appid) JOIN genres ge USING (genre_id)
    WHERE g.release_year >= 2015
), outcomes AS (
    SELECT genre, release_year,
           AVG(CASE WHEN rn IN ((c + 1) / 2, (c + 2) / 2) THEN reviews_all_games END)
               AS median_reviews_all,
           AVG(reached_hit) AS hit_share,
           AVG(CASE WHEN total_reviews >= :min_reviews THEN positive_share END)
               AS mean_positive_share
    FROM ranked GROUP BY genre, release_year
)
SELECT s.genre, s.release_year, s.paid_releases,
       ROUND(1.0 * s.paid_releases / y.n, 4) AS share_of_releases,
       ROUND(1.0 * s.paid_releases / LAG(s.paid_releases) OVER
             (PARTITION BY s.genre ORDER BY s.release_year) - 1, 4) AS yoy_growth,
       o.median_reviews_all, ROUND(o.hit_share, 4) AS hit_share,
       ROUND(o.mean_positive_share, 4) AS mean_positive_share
FROM supply s JOIN yearly y USING (release_year)
LEFT JOIN outcomes o USING (genre, release_year)
ORDER BY s.genre, s.release_year;

-- name: kpi_launch_crowding
-- Quintiles are ranked inside each release year, so growth of the market over time
-- cannot masquerade as a crowding effect. Same-day games always share a quintile.
WITH ranked AS (
    SELECT g.release_year, g.reviews_all_games, g.reached_hit, g.total_reviews,
           g.positive_share, c.competitors_28d,
           MIN(5, 1 + CAST(5 * PERCENT_RANK() OVER (
               PARTITION BY g.release_year ORDER BY c.competitors_28d) AS INTEGER)) AS quintile
    FROM v_outcome_games g JOIN v_launch_crowding c USING (appid)
    WHERE g.release_year >= 2015
)
SELECT release_year, quintile AS crowding_quintile, COUNT(*) AS games,
       ROUND(AVG(competitors_28d), 1) AS mean_competitors_28d,
       ROUND(AVG(reached_hit), 4) AS hit_share,
       ROUND(AVG(reviews_all_games >= 50), 4) AS share_50_reviews_lower_bound,
       ROUND(AVG(CASE WHEN total_reviews >= :min_reviews THEN positive_share END), 4)
           AS mean_positive_share
FROM ranked GROUP BY release_year, quintile ORDER BY release_year, quintile;

-- name: kpi_genre_crowding
-- Same idea against same-genre rivals only. 'Indie' is omitted: it covers most games.
WITH daily AS (
    SELECT ag.genre_id, g.release_jd, COUNT(*) AS n
    FROM v_paid_games g JOIN app_genres ag USING (appid)
    GROUP BY ag.genre_id, g.release_jd
), windows AS (
    SELECT genre_id, release_jd,
           SUM(n) OVER (PARTITION BY genre_id ORDER BY release_jd
                        RANGE BETWEEN 14 PRECEDING AND 14 FOLLOWING) - 1 AS rivals
    FROM daily
), ranked AS (
    SELECT ge.genre, w.rivals, g.reached_hit, g.reviews_all_games,
           MIN(5, 1 + CAST(5 * PERCENT_RANK() OVER (
               PARTITION BY ge.genre, g.release_year ORDER BY w.rivals) AS INTEGER)) AS quintile
    FROM v_outcome_games g JOIN app_genres ag USING (appid) JOIN genres ge USING (genre_id)
    JOIN windows w ON w.genre_id = ag.genre_id AND w.release_jd = g.release_jd
    WHERE g.release_year >= 2015
      AND ge.genre IN ('Action', 'Adventure', 'Casual', 'Massively Multiplayer', 'RPG',
                       'Racing', 'Simulation', 'Sports', 'Strategy')
)
SELECT genre, quintile AS crowding_quintile, COUNT(*) AS games,
       ROUND(AVG(rivals), 1) AS mean_same_genre_rivals_28d,
       ROUND(AVG(reached_hit), 4) AS hit_share,
       ROUND(AVG(reviews_all_games >= 50), 4) AS share_50_reviews_lower_bound
FROM ranked GROUP BY genre, quintile ORDER BY genre, quintile;

-- name: kpi_release_timing
-- Dates can be one day off (time zones), so read weekday results with care.
SELECT 'month' AS grain, release_month AS bucket, COUNT(*) AS games,
       ROUND(AVG(reached_hit), 4) AS hit_share,
       ROUND(AVG(reviews_all_games >= 50), 4) AS share_50_reviews_lower_bound
FROM v_outcome_games WHERE release_year >= 2015 GROUP BY release_month
UNION ALL
SELECT 'weekday_0_monday', release_weekday, COUNT(*), ROUND(AVG(reached_hit), 4),
       ROUND(AVG(reviews_all_games >= 50), 4)
FROM v_outcome_games WHERE release_year >= 2015 GROUP BY release_weekday
ORDER BY 1, 2;

-- name: kpi_early_access
-- The flag marks games STILL in Early Access at the snapshot. Graduated games count
-- as full releases, so this compares "never left" with "everything else".
SELECT release_year, is_early_access_now, COUNT(*) AS games,
       ROUND(AVG(reached_hit), 4) AS hit_share,
       ROUND(AVG(reviews_all_games >= 50), 4) AS share_50_reviews_lower_bound,
       ROUND(AVG(CASE WHEN total_reviews >= :min_reviews THEN positive_share END), 4)
           AS mean_positive_share
FROM v_outcome_games WHERE release_year >= 2015
GROUP BY release_year, is_early_access_now ORDER BY release_year, is_early_access_now;

-- name: kpi_studio_track_record
-- One row per game and role; co-developed games take their most experienced company.
WITH per_game AS (
    SELECT appid, role, MAX(prior_games) AS prior_games, MAX(prior_hits) AS prior_hits
    FROM v_studio_history GROUP BY appid, role
), labelled AS (
    SELECT h.role, g.reached_hit, g.reviews_all_games, g.total_reviews, g.positive_share,
           CASE WHEN h.prior_games = 0 THEN '1: no prior paid game'
                WHEN h.prior_hits = 0 AND h.prior_games <= 2 THEN '2: 1-2 prior, no hit'
                WHEN h.prior_hits = 0 THEN '3: 3+ prior, no hit'
                WHEN h.prior_hits = 1 THEN '4: one prior hit'
                ELSE '5: 2+ prior hits' END AS track_record
    FROM v_outcome_games g JOIN per_game h USING (appid)
    WHERE g.release_year >= 2015
)
SELECT role, track_record, COUNT(*) AS games,
       ROUND(AVG(reached_hit), 4) AS hit_share,
       ROUND(AVG(reviews_all_games >= 50), 4) AS share_50_reviews_lower_bound,
       ROUND(AVG(CASE WHEN total_reviews >= :min_reviews THEN positive_share END), 4)
           AS mean_positive_share
FROM labelled GROUP BY role, track_record ORDER BY role, track_record;

-- name: kpi_revenue_proxy
-- PROXY, not Steam revenue: reviews x assumed owners per review x current list price.
-- Ignores discounts, refunds, regional prices, taxes and Valve's share.
WITH valued AS (
    SELECT release_year, reviews_all_games * :sales_per_review * list_price_est AS proxy
    FROM v_outcome_games WHERE release_year >= 2015
), ranked AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY release_year ORDER BY proxy DESC) AS rn,
           COUNT(*) OVER (PARTITION BY release_year) AS c
    FROM valued
)
SELECT release_year, COUNT(*) AS games, :sales_per_review AS assumed_owners_per_review,
       ROUND(SUM(proxy) / 1e6, 1) AS gross_revenue_proxy_musd,
       ROUND(AVG(CASE WHEN rn IN ((c + 1) / 2, (c + 2) / 2) THEN proxy END), 0)
           AS median_game_proxy_usd,
       ROUND(SUM(CASE WHEN rn <= c / 100.0 THEN proxy END) / SUM(proxy), 4)
           AS top_1pct_share_of_proxy
FROM ranked GROUP BY release_year ORDER BY release_year;

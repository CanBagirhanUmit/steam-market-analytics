-- Disclosed AI use among paid releases, by listed release quarter. Supply only: no outcome is read.
-- Read-only: run by src/market_additions.py.
--
-- uses_ai is the store's disclosure flag. It does not show undisclosed use. Steam introduced the
-- disclosure in January 2024 and narrowed what must be disclosed in January 2026.
-- Parameters: :first_date, :provisional_from

-- name: ai_supply
-- 'provisional' marks releases dated from October 2026. They are more than twice as many as in either
-- of the first two quarters of 2026, although the snapshot ends on 20 December, so the dates are suspect.
SELECT release_year || '-Q' || ((release_month + 2) / 3) AS quarter,
       COUNT(*) AS paid_releases,
       COUNT(uses_ai) AS flag_known,
       SUM(uses_ai) AS disclosed,
       ROUND(AVG(uses_ai), 4) AS disclosed_share,
       MAX(release_date >= :provisional_from) AS provisional
FROM v_paid_games WHERE release_date >= :first_date
GROUP BY quarter ORDER BY quarter;

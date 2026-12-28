-- Steam user tags, 2015-2024. Read-only: run by src/market_additions.py, which adds the intervals.
--
-- Rules:
--   * 2025 is left out. Only 32% of its games have tags, against about 80% or more in every earlier year.
--   * A game without tags is never a comparison. Tags are missing mostly where reviews are missing,
--     so comparing with all games would make every tag look successful.
--   * Each tag is compared with the OTHER tagged games of the same release year. The expected hits are
--     those a tag would have if its games did as well as these, year by year.
--   * Tags are descriptive only. They stay banned from the prediction model.
-- Parameters: :first_year, :last_year, :growth_from, :min_games (games a tag needs),
--             :min_tags (1 = every tagged game; 20 = the sensitivity check, 20 being Steam's usual maximum)

-- name: tag_games
SELECT g.appid, g.release_year, g.reached_hit, COUNT(*) AS n_tags
FROM v_outcome_games g JOIN app_tags USING (appid)
WHERE g.release_year BETWEEN :first_year AND :last_year
GROUP BY g.appid HAVING COUNT(*) >= :min_tags
ORDER BY g.appid;

-- name: tag_links
-- The list of excluded tags was written before any hit share by tag was looked at.
WITH excluded (tag) AS (VALUES
    -- Same name as a store genre, which has its own chart.
    ('Action'), ('Adventure'), ('Casual'), ('Indie'), ('Massively Multiplayer'), ('Racing'), ('RPG'),
    ('Simulation'), ('Sports'), ('Strategy'), ('Early Access'), ('Design & Illustration'),
    -- Generic: number of players, dimensions, camera, input and format.
    ('Singleplayer'), ('Multiplayer'), ('2D'), ('3D'), ('2.5D'), ('3D Vision'), ('First-Person'),
    ('Third Person'), ('Controller'), ('Mouse only'), ('Short'), ('Tutorial'), ('Soundtrack'), ('Music'),
    -- Generic: praise or a broad mood, which players may add because a game did well.
    ('Great Soundtrack'), ('Replay Value'), ('Addictive'), ('Beautiful'), ('Classic'), ('Immersive'),
    ('Atmospheric'), ('Colorful'), ('Stylized'), ('Funny'), ('Difficult'), ('Emotional'), ('Modern'),
    ('Mature'), ('Family Friendly'), ('Linear'), ('Nonlinear'), ('Narrative'), ('Narration')
)
SELECT g.appid, t.tag
FROM v_outcome_games g JOIN app_tags USING (appid) JOIN tags t USING (tag_id)
WHERE g.release_year BETWEEN :first_year AND :last_year
  AND t.tag NOT IN (SELECT tag FROM excluded)
  AND t.tag_id IN (
      SELECT x.tag_id FROM app_tags x JOIN v_outcome_games o USING (appid)
      WHERE o.release_year BETWEEN :first_year AND :last_year
      GROUP BY x.tag_id HAVING COUNT(*) >= :min_games)
ORDER BY g.appid, t.tag;

-- name: tag_summary
WITH tagged AS (
    SELECT g.appid, g.release_year, g.reached_hit
    FROM v_outcome_games g JOIN app_tags USING (appid)
    WHERE g.release_year BETWEEN :first_year AND :last_year
    GROUP BY g.appid HAVING COUNT(*) >= :min_tags
), yearly AS (
    SELECT release_year, COUNT(*) AS games, SUM(reached_hit) AS hits FROM tagged GROUP BY release_year
), tag_year AS (
    SELECT x.tag_id, g.release_year, COUNT(*) AS games, SUM(g.reached_hit) AS hits
    FROM tagged g JOIN app_tags x USING (appid) GROUP BY x.tag_id, g.release_year
)
SELECT t.tag, SUM(n.games) AS games, SUM(n.hits) AS hits,
       SUM(n.games * 1.0 * (y.hits - n.hits) / (y.games - n.games)) AS expected_hits,
       SUM(CASE WHEN n.release_year = :growth_from THEN n.games ELSE 0 END) AS games_from,
       SUM(CASE WHEN n.release_year = :last_year THEN n.games ELSE 0 END) AS games_to,
       SUM(CASE WHEN n.release_year = :growth_from THEN 1.0 * n.games / y.games ELSE 0 END) AS share_from,
       SUM(CASE WHEN n.release_year = :last_year THEN 1.0 * n.games / y.games ELSE 0 END) AS share_to
FROM tag_year n JOIN yearly y USING (release_year) JOIN tags t USING (tag_id)
GROUP BY t.tag ORDER BY t.tag;

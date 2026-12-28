"""Tag comparisons, AI supply and the AI outcome analysis. Synthetic data; no network, no steam.db.

Usage (from the project root):
    .venv/Scripts/python.exe -m unittest discover -s tests
"""

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from src import ai_outcomes as ai
from src import config as cfg
from src import market_additions as ma
from src.retention_features import wilson
from views import common


def warehouse(games: list[tuple], tags: dict[int, list[str]]) -> sqlite3.Connection:
    """In-memory stand-in for steam.db. `games`: appid, release_date, reached_hit, uses_ai."""
    con = sqlite3.connect(":memory:")
    con.executescript("CREATE TABLE v_paid_games "
                      "(appid, release_date, release_year, release_month, reached_hit, uses_ai);"
                      "CREATE VIEW v_outcome_games AS SELECT * FROM v_paid_games WHERE release_date <= '2024-12-31';"
                      "CREATE TABLE tags (tag_id INTEGER PRIMARY KEY, tag); CREATE TABLE app_tags (appid, tag_id);")
    con.executemany("INSERT INTO v_paid_games VALUES (?, ?, ?, ?, ?, ?)",
                    [(a, d, int(d[:4]), int(d[5:7]), h, u) for a, d, h, u in games])
    names = {t: i for i, t in enumerate(sorted({t for ts in tags.values() for t in ts}), 1)}
    con.executemany("INSERT INTO tags VALUES (?, ?)", [(i, t) for t, i in names.items()])
    con.executemany("INSERT INTO app_tags VALUES (?, ?)", [(a, names[t]) for a, ts in tags.items() for t in ts])
    return con


def random_tags(seed: int = 0) -> tuple[list[tuple], dict[int, list[str]]]:
    rng, games, tags = np.random.default_rng(seed), [], {}
    for appid in range(1, 1201):
        year = int(rng.integers(2014, 2027))
        games.append((appid, f"{year}-0{rng.integers(1, 10)}-15", int(rng.random() < 0.3), int(rng.integers(0, 2))))
        if rng.random() < 0.8:
            tags[appid] = [t for t, chance in (("Horror", 0.5), ("Puzzle", 0.5), ("Indie", 0.5), ("Rare", 0.02))
                           if rng.random() < chance]
            tags[appid].append("Filler")
    return games, tags


class TagQueries(unittest.TestCase):
    def setUp(self):
        self.games, self.tags = random_tags()
        self.con = warehouse(self.games, self.tags)
        self.addCleanup(self.con.close)
        self.sql, self.params = ma.queries(ma.SQL_TAGS), ma.TAG_PARAMS | {"min_games": 50}

    def test_only_tagged_games_of_2015_to_2024(self):
        games = ma.read(self.con, self.sql["tag_games"], self.params)
        self.assertEqual((games["release_year"].min(), games["release_year"].max()), (2015, 2024))
        expected = {a for a, d, *_ in self.games if "2015" <= d[:4] <= "2024" and a in self.tags}
        self.assertEqual(set(games["appid"]), expected)

    def test_generic_genre_and_rare_tags_are_left_out(self):
        links = ma.read(self.con, self.sql["tag_links"], self.params)
        self.assertEqual(set(links["tag"]), {"Horror", "Puzzle", "Filler"})  # not Indie (genre) or Rare

    def test_comparison_is_the_other_tagged_games_of_the_same_year(self):
        table = ma.read(self.con, self.sql["tag_summary"], self.params).set_index("tag")
        frame = pd.DataFrame(self.games, columns=["appid", "date", "hit", "ai"])
        frame["year"] = frame["date"].str[:4].astype(int)
        frame = frame[frame["year"].between(2015, 2024) & frame["appid"].isin(self.tags)]
        has = frame["appid"].map(lambda a: "Horror" in self.tags[a])
        expected = sum(has[rows.index].sum() * rows.loc[~has[rows.index], "hit"].mean()
                       for _, rows in frame.groupby("year"))
        self.assertAlmostEqual(table.loc["Horror", "expected_hits"], expected)
        self.assertEqual(table.loc["Horror", "hits"], frame.loc[has, "hit"].sum())

    def test_python_and_sql_agree(self):
        games = ma.read(self.con, self.sql["tag_games"], self.params)
        links = ma.read(self.con, self.sql["tag_links"], self.params)
        tags = ["Horror", "Puzzle"]
        out = ma.tag_estimates(games, links, np.ones((2, len(games))), tags, (2021, 2024)).set_index("tag")
        sql = ma.read(self.con, self.sql["tag_summary"], self.params).set_index("tag").loc[tags]
        np.testing.assert_allclose(out["relative"], sql["hits"] / sql["expected_hits"])
        np.testing.assert_allclose(out["growth"], sql["share_to"] / sql["share_from"])
        np.testing.assert_allclose(out["relative_low"], out["relative"])  # equal weights change nothing

    def test_full_tag_check_keeps_only_games_with_that_many_tags(self):
        games = ma.read(self.con, self.sql["tag_games"], self.params | {"min_tags": 3})
        self.assertTrue((games["n_tags"] >= 3).all())
        self.assertEqual(set(games["n_tags"]), {n for n in games["appid"].map(lambda a: len(self.tags[a]))})

    def test_a_weight_counts_like_repeated_games(self):
        games = pd.DataFrame({"appid": range(8), "release_year": 2020, "reached_hit": [1, 0, 1, 0, 1, 0, 0, 0]})
        links = pd.DataFrame({"appid": [0, 1, 2], "tag": "A"})
        weights = np.array([[2, 1, 0, 1, 1, 3, 0, 1]])
        out = ma.tag_estimates(games, links, weights, ["A"]).iloc[0]
        self.assertAlmostEqual(out["relative_low"], (2 / 3) / (1 / 6))

    def test_tags_and_ai_stay_out_of_the_model(self):
        self.assertFalse([f for f in cfg.PRELAUNCH_FEATURES if "tag" in f or "ai" in f.split("_")])
        self.assertTrue({"n_tags", "uses_ai"} <= set(cfg.PRELAUNCH_FORBIDDEN_FEATURES))
        source = (cfg.ROOT / "src" / "prelaunch_features.py").read_text(encoding="utf-8")
        self.assertNotIn("app_tags", source)


class AiSupply(unittest.TestCase):
    def test_quarters_unknown_flags_and_provisional_mark(self):
        con = warehouse([(1, "2023-12-31", 0, 1), (2, "2024-01-01", 0, 1), (3, "2024-03-31", 0, 0),
                         (4, "2024-03-31", 0, None), (5, "2026-09-30", 0, 1), (6, "2026-10-01", 0, 1)], {})
        self.addCleanup(con.close)
        out = ma.read(con, ma.queries(ma.SQL_AI)["ai_supply"], ma.AI_PARAMS).set_index("quarter")
        self.assertEqual(list(out.index), ["2024-Q1", "2026-Q3", "2026-Q4"])
        self.assertEqual(tuple(out.loc["2024-Q1", ["paid_releases", "flag_known", "disclosed"]]), (3, 2, 1))
        self.assertEqual(out.loc["2024-Q1", "disclosed_share"], 0.5)
        self.assertEqual(list(out["provisional"]), [0, 0, 1])

    def test_no_outcome_is_read(self):
        sql = ma.queries(ma.SQL_AI)["ai_supply"]
        for name in ("app_metrics", "v_outcome_games", "review", "reached_hit"):
            self.assertNotIn(name, sql)


def launches(effect: float, n: int = 6000, seed: int = 1) -> pd.DataFrame:
    """Games whose real chance follows the score, plus `effect` log-odds if they disclose AI use.

    Games with low scores disclose more often, so the raw gap is negative even without an effect.
    """
    rng = np.random.default_rng(seed)
    score = rng.normal(-1.5, 1.2, n)
    disclosed = rng.random(n) < expit(-1 - 0.8 * (score + 1.5))
    return pd.DataFrame({"appid": np.arange(n), "p_calibrated": expit(score), "uses_ai": disclosed.astype(float),
                         "hit": (rng.random(n) < expit(score + effect * disclosed)).astype(float),
                         "dev_cluster": rng.integers(0, n // 2, n)})


class AiMethod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.object(cfg, "PRELAUNCH_BOOTSTRAPS", 200):
            cls.none = ai.analyse(launches(0.0))[0].set_index("measure")
            cls.lower, cls.bands = ai.analyse(launches(-1.0))
        cls.lower = cls.lower.set_index("measure")

    def test_regression_matches_scikit_learn_with_weights(self):
        frame = launches(-0.5, 2000)
        x = np.column_stack([np.ones(2000), frame["uses_ai"], logit(frame["p_calibrated"])])
        weights = np.vstack([np.ones(2000), np.random.default_rng(2).integers(0, 4, 2000)])
        ours = ai.fit_logistic(x, frame["hit"].to_numpy(), weights)
        for w, beta in zip(weights, ours):
            theirs = LogisticRegression(alpha=0, tol=1e-10, max_iter=1000).fit(x[:, 1:], frame["hit"], sample_weight=w)
            np.testing.assert_allclose(beta, [*theirs.intercept_, *theirs.coef_[0]], atol=1e-4)

    def test_score_differences_alone_give_a_raw_gap_but_no_adjusted_gap(self):
        self.assertLess(self.none.loc["raw_gap", "high"], 0)
        for name, neutral in (("adjusted_gap", 0), ("adjusted_odds_ratio", 1)):
            self.assertLess(self.none.loc[name, "low"], neutral)
            self.assertGreater(self.none.loc[name, "high"], neutral)

    def test_a_real_difference_is_found(self):
        self.assertLess(self.lower.loc["adjusted_gap", "high"], 0)
        self.assertLess(self.lower.loc["adjusted_odds_ratio", "low"], np.exp(-1))
        self.assertGreater(self.lower.loc["adjusted_odds_ratio", "high"], np.exp(-1))
        self.assertLess(self.lower.loc["band_matched_gap", "high"], 0)

    def test_parts_add_up(self):
        value = self.lower["value"]
        self.assertAlmostEqual(value["raw_gap"], value["hit_share_disclosed"] - value["hit_share_undisclosed"])
        self.assertAlmostEqual(value["adjusted_gap"], value["hit_share_disclosed"] - value["expected_if_undisclosed"])
        self.assertEqual(self.bands["games"].sum(), 6000)
        self.assertEqual(self.bands["hits"].sum(), value["hits_disclosed"] + value["hits_undisclosed"])

    def test_unknown_flags_and_outcomes_are_left_out_and_counted(self):
        frame = launches(0.0, 1500)
        frame.loc[:9, "uses_ai"], frame.loc[5:24, "hit"] = np.nan, np.nan
        with mock.patch.object(cfg, "PRELAUNCH_BOOTSTRAPS", 20):
            value = ai.analyse(frame)[0].set_index("measure")["value"]
        self.assertEqual((value["left_out_no_flag"], value["left_out_no_outcome"]), (10, 15))
        self.assertEqual(value["games_disclosed"] + value["games_undisclosed"], 1475)

    def test_band_matching_ignores_bands_without_both_kinds(self):
        y, disclosed = np.array([1, 0, 0, 1, 1.0]), np.array([True, True, False, False, True])
        gap = ai.matched_gap(y, disclosed, np.array([0, 0, 0, 0, 1]), np.ones((1, 5)))
        self.assertAlmostEqual(gap[0], 0.0)  # band 1 has no game to compare with

    def test_flag_hash_sees_every_change_but_not_the_order(self):
        flags = pd.DataFrame({"appid": [1, 2, 3], "uses_ai": [1, 0, np.nan]})
        first = ai.flags_sha(flags)
        self.assertEqual(ai.flags_sha(flags[::-1]), first)
        self.assertNotEqual(ai.flags_sha(flags.fillna(0)), first)


class Gate2025(unittest.TestCase):
    """2025 may run only after the blind test, once, and with a method committed before it."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.committed = datetime(2026, 12, 29, tzinfo=timezone.utc)
        for target, name, value in ((cfg, "BLIND_DIR", self.folder),
                                    (cfg, "BLIND_PREDICTIONS_PATH", self.folder / "predictions.csv"),
                                    (ai, "require_blind_record", mock.Mock()),
                                    (ai, "require_committed", mock.Mock()),
                                    (ai, "committed_at", lambda name: self.committed)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        # Any attempt to read the disclosure flags before the gate would show up here.
        self.reader = mock.Mock(side_effect=AssertionError("read before the gate"))

    def scored(self, at: str = "2027-01-04T10:00:00+00:00"):
        frame = launches(0.0, 1500)
        frame[["appid", "dev_cluster", "p_calibrated"]].to_csv(self.folder / "predictions.csv", index=False)
        frame[["appid", "hit"]].iloc[:-7].to_csv(self.folder / "scored_games.csv", index=False)
        (self.folder / "scoring_run.json").write_text(json.dumps({"scored_at": at}), encoding="utf-8")
        return frame[["appid", "uses_ai"]]

    def test_refused_without_outcomes(self):
        with mock.patch.object(ai, "disclosure", self.reader), self.assertRaisesRegex(SystemExit, "no outcomes yet"):
            ai.run(2025)

    def test_refused_if_the_method_was_committed_after_scoring(self):
        self.scored(at="2026-12-28T10:00:00+00:00")
        with self.assertRaisesRegex(SystemExit, "not pre-committed"):
            ai.run(2025)

    def test_refused_if_uncommitted(self):
        self.scored()
        with mock.patch.object(ai, "require_committed", side_effect=SystemExit("commit these first")), \
                self.assertRaisesRegex(SystemExit, "commit these first"):
            ai.run(2025)

    def test_refused_if_the_flags_changed(self):
        flags = self.scored()
        with mock.patch.object(ai, "disclosure", return_value=flags), \
                self.assertRaisesRegex(SystemExit, "flags differ"):
            ai.run(2025)

    def test_runs_once_with_the_same_method(self):
        flags = self.scored()
        with mock.patch.object(ai, "disclosure", return_value=flags), \
                mock.patch.object(ai, "FLAGS_2025_SHA256", ai.flags_sha(flags)), \
                mock.patch.object(cfg, "PRELAUNCH_BOOTSTRAPS", 20), contextlib.redirect_stdout(io.StringIO()):
            ai.run(2025)
            summary = pd.read_csv(self.folder / "ai_outcomes_2025.csv").set_index("measure")["value"]
            self.assertEqual(summary["left_out_no_outcome"], 7)
            with self.assertRaisesRegex(SystemExit, "runs once"):
                ai.run(2025)

    def test_2026_has_no_outcome_analysis(self):
        self.assertEqual(ai.YEARS, (2024, 2025))
        with self.assertRaisesRegex(SystemExit, "no outcome analysis"):
            ai.run(2026)


class AppIntervals(unittest.TestCase):
    def test_wilson_matches_the_pipeline(self):
        hits, games = np.array([0, 3, 50]), np.array([10, 40, 60])
        np.testing.assert_allclose(common.wilson(hits, games), wilson(hits, games))

    def test_gap_matches_newcombes_published_example(self):
        gap, low, high = common.share_gap(56, 70, 48, 80)  # Newcombe 1998, method 10, case (a)
        self.assertEqual([round(v, 4) for v in (gap, low, high)], [0.2, 0.0524, 0.3339])


if __name__ == "__main__":
    unittest.main()

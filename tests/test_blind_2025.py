"""Locks, blinding and scoring of the 2025 test. Synthetic data; no network, no database.

Usage (from the project root):
    .venv/Scripts/python.exe -m unittest discover -s tests
"""

import contextlib
import io
import json
import re
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src import blind_2025 as blind
from src import config as cfg
from src import fetch_outcomes as fo
from src import prereg
from src.prelaunch_features import build


def quiet(call, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


class CommitGate(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.git("init", "-q")
        (self.root / "rules.md").write_bytes(b"a\nb\n")

    def git(self, *args):
        done = prereg.git("-c", "user.name=t", "-c", "user.email=t@example.test", "-c", "commit.gpgsign=false",
                          *args, root=self.root)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_only_committed_unchanged_files_pass(self):
        self.git("commit", "-q", "--allow-empty", "-m", "start")
        self.assertEqual(prereg.uncommitted(["rules.md"], self.root), ["rules.md"])  # untracked
        self.git("add", "rules.md")
        self.assertEqual(prereg.uncommitted(["rules.md"], self.root), ["rules.md"])  # only staged
        self.git("commit", "-q", "-m", "rules")
        prereg.require_committed(["rules.md"], self.root)
        self.assertFalse(prereg.is_pushed("rules.md", self.root))
        self.assertIsNotNone(prereg.committed_at("rules.md", self.root).tzinfo)
        (self.root / "rules.md").write_bytes(b"a\nc\n")
        with self.assertRaises(SystemExit):
            prereg.require_committed(["rules.md"], self.root)

    def test_hash_ignores_line_endings_only(self):
        first = prereg.text_sha(self.root / "rules.md")
        (self.root / "rules.md").write_bytes(b"a\r\nb\r\n")
        self.assertEqual(prereg.text_sha(self.root / "rules.md"), first)
        (self.root / "rules.md").write_bytes(b"a\nb \n")
        self.assertNotEqual(prereg.text_sha(self.root / "rules.md"), first)


class PredictionLock(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        names = {"BLIND_PREDICTIONS_PATH": "p.csv", "BLIND_LOCK_PATH": "lock.json", "PREREGISTRATION_PATH": "r.md",
                 "PRELAUNCH_MODEL_PATH": "m.joblib", "DECISION_SETTINGS_PATH": "d.json"}
        for constant, name in names.items():
            path = Path(folder.name) / name
            path.write_text(name, encoding="utf-8")
            patch = mock.patch.object(cfg, constant, path)
            patch.start()
            self.addCleanup(patch.stop)
        cfg.BLIND_LOCK_PATH.write_text(json.dumps({
            "preregistration_sha256": prereg.text_sha(cfg.PREREGISTRATION_PATH),
            "predictions_sha256": prereg.text_sha(cfg.BLIND_PREDICTIONS_PATH),
            "models_sha256": prereg.text_sha(cfg.PRELAUNCH_MODEL_PATH),
            "decision_settings_sha256": prereg.text_sha(cfg.DECISION_SETTINGS_PATH)}), encoding="utf-8")

    def test_any_change_is_refused(self):
        prereg.load_lock()
        for path in (cfg.BLIND_PREDICTIONS_PATH, cfg.PREREGISTRATION_PATH, cfg.PRELAUNCH_MODEL_PATH,
                     cfg.DECISION_SETTINGS_PATH):
            before = path.read_bytes()
            path.write_bytes(before + b"x")
            with self.assertRaises(SystemExit):
                prereg.load_lock()
            path.write_bytes(before)
        prereg.load_lock()

    def test_predictions_are_made_once(self):
        with self.assertRaisesRegex(SystemExit, "already exist"):
            blind.run_predict()


def small_warehouse(seed: int = 0) -> dict:
    rng, n = np.random.default_rng(seed), 1200
    dates = pd.to_datetime(rng.integers(pd.Timestamp("2013-01-01").value // 10**9,
                                        pd.Timestamp("2026-06-01").value // 10**9, n), unit="s").normalize()
    games = pd.DataFrame({
        "appid": np.arange(1, n + 1), "name": "g", "release_date": dates.strftime("%Y-%m-%d"),
        "release_jd": (dates - pd.Timestamp("1970-01-01")).days, "release_year": dates.year,
        "release_month": dates.month, "release_weekday": dates.day_of_week, "mac": 0, "linux": 0,
        "list_price_est": rng.choice([4.99, 19.99, 199.99], n), "is_early_access_now": 0,
        "review_status": "observed", "reached_hit": rng.integers(0, 2, n).astype(float),
        "reviews_all_games": rng.integers(0, 2000, n)})
    studios = pd.DataFrame({"appid": np.tile(games["appid"], 2), "company_id": rng.integers(1, 80, 2 * n),
                            "role": np.repeat(["developer", "publisher"], n)})
    return {"games": games, "companies": studios,
            "genres": pd.DataFrame({"appid": games["appid"], "label": rng.choice(["Action", "RPG"], n)}),
            "categories": pd.DataFrame({"appid": games["appid"], "label": "Single-player"}),
            "languages": pd.DataFrame({"appid": games["appid"], "n_languages": 1, "n_audio_languages": 0})}


class BlindFeatures(unittest.TestCase):
    def setUp(self):
        self.tables = small_warehouse()
        self.frozen = build(self.tables)

    def test_later_outcomes_cannot_reach_a_feature(self):
        rows = blind.blind_features(self.tables, self.frozen)
        self.assertEqual(set(rows["release_date"].str[:4]), {"2025"})
        self.assertFalse(set(blind.OUTCOME_COLUMNS) & set(rows))
        games = self.tables["games"].copy()
        late = games["release_date"] > cfg.OUTCOME_CUTOFF
        games.loc[late, "reached_hit"] = 1 - games.loc[late, "reached_hit"]
        pd.testing.assert_frame_equal(blind.blind_features(self.tables | {"games": games}, self.frozen), rows)

    def test_changed_history_is_refused(self):
        games = self.tables["games"].copy()
        early = games["release_date"] < "2020-01-01"
        games.loc[early, "reached_hit"] = 1 - games.loc[early, "reached_hit"]
        with self.assertRaises(SystemExit):
            blind.blind_features(self.tables | {"games": games}, self.frozen)


def scored_frame(n: int = 4000, shift: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Outcomes drawn from the calibrated probabilities, optionally wrong by `shift` log-odds."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-4.2, 2.0, n)
    expit = lambda v: 1 / (1 + np.exp(-v))
    return pd.DataFrame({
        "appid": np.arange(n), "dev_cluster": rng.integers(0, n // 2, n), "no_studio_hit": (z < -3).astype(int),
        "p_logistic_regression": expit(z + 0.8), "p_lightgbm": expit(z + rng.normal(0, 0.5, n)),
        "p_calibrated": expit(z), "hit": (rng.random(n) < expit(z + shift)).astype(int)})


LOCK = {"tau_star": 1 / 3, "payoff": {"gain_hit_usd": 100.0, "loss_flop_usd": 50.0, "gain_loss_ratio": 2.0,
        "net_share_of_gross": 0.2, "median_hit_gross_proxy_usd": 750.0, "owners_per_review_assumption": 30,
        "stake_usd": 50.0}, "train_hit_rate": 0.12, "rules": blind.rules()}


class Scoring(unittest.TestCase):
    def test_pass_marks_can_pass_and_fail(self):
        good = blind.results(scored_frame(), LOCK)["pass_marks"]
        self.assertTrue(good["passed"].all(), good.to_string())
        bad = blind.results(scored_frame(shift=-2.0), LOCK)["pass_marks"].set_index("claim")
        self.assertEqual(bad.loc["calibration", "passed"], 0)

    def test_payoff_and_segments_recomputed_by_hand(self):
        frame = scored_frame()
        tables = blind.results(frame, LOCK)
        signed = frame[frame["p_calibrated"] >= 1 / 3]
        by_hand = 100.0 * signed["hit"].sum() - 50.0 * (1 - signed["hit"]).sum()
        self.assertAlmostEqual(tables["policies"].set_index("policy").loc["calibrated, tau*", "net_payoff_usd"], by_hand)
        parts = tables["segments"].set_index("subset")
        self.assertAlmostEqual(parts.loc["all games", "net_payoff_usd"], by_hand)
        self.assertEqual(parts["games"].iloc[1:].sum(), len(frame))

    def test_results_are_written_once(self):
        tables = blind.results(scored_frame(1000), LOCK)
        with tempfile.TemporaryDirectory() as folder:
            quiet(blind.write_results, tables, Path(folder))
            with self.assertRaises(SystemExit):
                blind.write_results(tables, Path(folder))

    def test_outcomes_join_the_right_labels(self):
        con = sqlite3.connect(":memory:")
        con.executescript(fo.OUTCOMES_SCHEMA)
        counts = {1: {fo.TOTAL: 1200, fo.FIRST_LONG: 700, fo.TOTAL_STEAM: 400, fo.FIRST_SHORT: 499},
                  2: {fo.TOTAL: 300}}
        for appid, series in counts.items():
            for name, n in series.items():
                con.execute("INSERT INTO review_counts (job_id, appid, series, window_start, window_end, positive, "
                            "negative) VALUES (?, ?, ?, 0, 1, ?, 0)", (f"{name}:{appid}", appid, name, n))
        table = pd.DataFrame({"appid": [1, 2, 3], "release_date": "2025-05-01", "p_calibrated": 0.1})
        got = blind.join_outcomes(table, con).set_index("appid")
        expected = {"hit": (1, 0), "hit_steam_purchases": (0, 0), "hit_first_365_days": (1, 0),
                    "hit_first_90_days": (0, 0), "hit_250_reviews": (1, 1), "hit_1000_reviews": (1, 0)}
        for column, values in expected.items():
            self.assertEqual(tuple(got.loc[[1, 2], column]), values, column)
            self.assertTrue(np.isnan(got.loc[3, column]), column)  # never fetched: unresolved
        self.assertEqual(got["reason"].fillna("scored").tolist(), ["scored", "scored", "unresolved"])


class LeftOut(unittest.TestCase):
    """Games without a label: counted, described and bounded, but never scored."""

    def setUp(self):
        # Every 50th game by score, so that some lie between the signing threshold and the top 10%.
        frame = scored_frame(1500).sort_values("p_calibrated").reset_index(drop=True)
        self.left_out = frame.iloc[::50].drop(columns="hit").assign(reason="unavailable").reset_index(drop=True)
        self.frame = frame.drop(frame.index[::50]).reset_index(drop=True)
        self.tables = blind.results(self.frame, LOCK, self.left_out)

    def test_metrics_ignore_them(self):
        alone = blind.results(self.frame, LOCK)
        for name in ("metrics", "calibration", "policies", "pass_marks", "scored_games"):
            pd.testing.assert_frame_equal(self.tables[name], alone[name])
        self.assertEqual(alone["left_out"].set_index("games_are")["games"].tolist(), [len(self.frame), 0, 0])

    def test_they_are_counted_and_described(self):
        row = self.tables["left_out"].set_index("games_are").loc["unavailable"]
        self.assertEqual((row["games"], row["share"]), (30, 30 / 1500))
        self.assertAlmostEqual(row["mean_predicted"], self.left_out["p_calibrated"].mean())
        self.assertAlmostEqual(row["expected_hits"], self.left_out["p_calibrated"].sum())
        self.assertEqual(self.tables["left_out_games"]["appid"].tolist(), self.left_out["appid"].tolist())

    def test_no_outcome_falls_outside_the_bounds(self):
        bounds = self.tables["left_out_bounds"]
        everything = pd.concat([self.frame, self.left_out], ignore_index=True)
        rng = np.random.default_rng(0)
        for chance in (0.0, 0.05, 0.5, 0.95, 1.0):
            hits = (rng.random(len(self.left_out)) < chance).astype(int)
            marks = blind.results(everything.assign(hit=[*self.frame["hit"], *hits]), LOCK)["pass_marks"]
            self.assertTrue((marks["value"] >= bounds["lowest"] - 1e-9).all(), marks.to_string())
            self.assertTrue((marks["value"] <= bounds["highest"] + 1e-9).all(), marks.to_string())
        self.assertTrue((bounds["lowest"] < bounds["highest"]).all())

    def score(self, unavailable: int, unresolved: int) -> dict:
        """The scoring command on files: 1,000 games, some without an answer."""
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        frame = scored_frame(1000).assign(release_date="2025-05-01")
        con = sqlite3.connect(root / "o.db")
        con.executescript(fo.OUTCOMES_SCHEMA)
        for i, (appid, hit) in enumerate(frame[["appid", "hit"]].itertuples(index=False)):
            if i >= unavailable + unresolved:
                n = 600 * hit
                con.execute("INSERT INTO review_counts (job_id, appid, series, window_start, window_end, positive, "
                            "negative) VALUES (?, ?, ?, 0, 1, ?, 0)", (str(appid), int(appid), fo.TOTAL, int(n)))
            elif i < unavailable:
                con.executemany("INSERT INTO empty_answers VALUES (?, ?, ?, ?)",
                                [(int(appid), 1, "2027-01-02T12:00:00+00:00", None),
                                 (int(appid), 2, "2027-01-03T12:00:00+00:00", 0)])
        con.commit()
        con.close()
        frame.drop(columns="hit").to_csv(root / "p.csv", index=False)
        with mock.patch.multiple(cfg, BLIND_DIR=root, OUTCOMES_DB_PATH=root / "o.db",
                                 BLIND_PREDICTIONS_PATH=root / "p.csv"), \
             mock.patch.object(blind, "require_blind_record", return_value=LOCK | {"code_sha256": {}}), \
             mock.patch.object(blind, "name_of", return_value="p.csv"), \
             mock.patch.object(blind, "committed_at", return_value=datetime(2026, 12, 29, tzinfo=timezone.utc)):
            quiet(blind.run_score)
        return json.loads((root / "scoring_run.json").read_text(encoding="utf-8"))

    def test_unavailable_games_do_not_block_scoring(self):
        run = self.score(unavailable=20, unresolved=5)
        self.assertEqual((run["games_scored"], run["games_unavailable"], run["games_unresolved"]), (975, 20, 5))
        self.assertTrue(run["bounds_required_next_to_claims"])
        self.assertFalse(self.score(unavailable=10, unresolved=0)["bounds_required_next_to_claims"])

    def test_unresolved_games_still_block_it(self):
        with self.assertRaisesRegex(SystemExit, "6 games are unresolved"):
            self.score(unavailable=0, unresolved=6)


class WrittenRules(unittest.TestCase):
    def test_document_and_settings_agree(self):
        text = re.sub(r"\s+", " ", cfg.PREREGISTRATION_PATH.read_text(encoding="utf-8").replace("**", ""))
        lock = json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))
        low, high = cfg.BLIND_CALIBRATION_RANGE
        for claim in (f"{cfg.BLIND_GAMES:,} paid games", f"{cfg.HIT_REVIEWS} or more reviews",
                      f"at least {cfg.BLIND_MIN_LIFT:g}", f"between {low:g} and {high:g}",
                      f"{cfg.BLIND_MAX_UNRESOLVED:.1%} of games", f"{lock['tau_star']:.4f}",
                      f"{lock['calibrator']['intercept']:.4f}".replace("-", "−"), "2 January 2027",
                      cfg.OUTCOME_SAMPLE_SHA256, lock["models_sha256"], lock["features_sha256"],
                      f"{cfg.OUTCOME_LONG_DAYS} days", f"{cfg.OUTCOME_SHORT_DAYS} days",
                      f"at least {cfg.UNAVAILABLE_MIN_HOURS} hours apart",
                      f"more than {cfg.BLIND_UNAVAILABLE_FLAG:.0%} of the games are unavailable"):
            self.assertIn(claim, text)
        self.assertEqual(len(cfg.OUTCOME_SAMPLE_SHA256), 64)

    def test_every_rule_file_exists(self):
        self.assertEqual([n for n in prereg.RULE_FILES if not (cfg.ROOT / n).exists()], [])


if __name__ == "__main__":
    unittest.main()

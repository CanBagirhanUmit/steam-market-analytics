"""Windows, staged requests, sampling and yearly estimates. Synthetic data; no network, no database.

Usage (from the project root):
    .venv/Scripts/python.exe -m unittest discover -s tests
"""

import contextlib
import io
import json
import sqlite3
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd

from src import config as cfg
from src import fetch_outcomes as fo
from src.equal_time import yearly_share
from src.fetch_steam_api import SCHEMA, JobFailed, Retryable, StopRun, unix
from src.outcome_sample import draw, sample_sha, stratum_of

DAY = 86_400


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class FakeSteam:
    """Answers GetAppReviews from a list of (created, updated, bought on Steam) per game."""

    def __init__(self, reviews: dict, filter_on: int = 0):
        self.reviews, self.filter_on, self.asked = reviews, filter_on, []
        self.interval = cfg.FAST_REQUEST_INTERVAL_S

    def get(self, url, params, parse, notify):
        query = json.loads(params["input_json"])
        self.asked.append(query)
        reviews = self.reviews.get(query["appid"])
        if reviews == "broken":
            raise JobFailed("HTTP 500", 500, 6)
        if reviews is None:
            return parse(FakeResponse({"response": {}})), 200, 1
        found = [r for r in reviews if query["date_range_start"] <= r[self.filter_on] <= query["date_range_end"]
                 and (r[2] or query["purchase_type"] == cfg.PURCHASE_ALL)]
        body = {"query_summary": {"total_positive": len(found), "total_negative": 0},
                "total_matching": len(found),
                "reviews": [{"timestamp_created": c, "timestamp_updated": u, "voted_up": True}
                            for c, u, _ in found[:query["num_per_page"]]]}
        return parse(FakeResponse({"response": body})), 200, 1


def database():
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA)
    return con


def simulated_games(n: int, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Games around the 500-review line, some with Early Access reviews or late growth."""
    rng, games, reviews = np.random.default_rng(seed), [], {}
    for appid in range(1, n + 1):
        release = datetime(2024, 1, 1) + timedelta(days=int(rng.integers(0, 366)))
        base, size = unix(release), int(rng.choice([0, 40, 450, 520, 700, 1500]))
        days = rng.uniform(rng.choice([-200, 0]), rng.choice([30, 120, 500]), size)
        created = (base + days * DAY).astype(int)
        steam = rng.random(size) < 0.8
        reviews[appid] = [(int(c), int(c) + DAY, bool(s)) for c, s in zip(created, steam)]
        games.append((appid, release.date().isoformat()))
    return pd.DataFrame(games, columns=["appid", "release_date"]), reviews


class Windows(unittest.TestCase):
    def test_exact_edges(self):
        job = fo.make_job(fo.FIRST_LONG, 1, "2025-03-10")
        self.assertEqual(job.start, int(datetime(2025, 3, 9, tzinfo=timezone.utc).timestamp()))
        self.assertEqual(job.end, int(datetime(2026, 3, 10, tzinfo=timezone.utc).timestamp()) - 1)
        self.assertEqual(fo.make_job(fo.FIRST_SHORT, 1, "2025-03-10").end - job.start + 1, 91 * DAY)

    def test_same_length_every_year(self):
        lengths = {(lambda w: (w[1] - w[0]).days)(fo.window(fo.FIRST_LONG, d))
                   for d in ("2015-03-01", "2019-06-30", "2020-02-29", "2023-12-31", "2025-12-31")}
        self.assertEqual(lengths, {cfg.OUTCOME_LONG_DAYS + cfg.OUTCOME_EARLY_DAYS})

    def test_windows_are_nested(self):
        for day in pd.date_range("2015-01-01", "2025-12-31", freq="17D"):
            total, long, short = (fo.window(s, day.date().isoformat())
                                  for s in (fo.TOTAL, fo.FIRST_LONG, fo.FIRST_SHORT))
            self.assertTrue(total[0] <= long[0] <= short[0] and short[1] <= long[1] <= total[1])

    def test_last_2025_game_is_complete_before_the_download(self):
        _, stop = fo.window(fo.TOTAL, "2025-12-31")
        self.assertLess(stop, datetime.fromisoformat(cfg.BLIND_DOWNLOAD_FROM))
        self.assertTrue(fo.too_early(datetime(2027, 1, 1, 23, 59, tzinfo=timezone.utc)))
        self.assertFalse(fo.too_early(datetime(2027, 1, 2, tzinfo=timezone.utc)))


class StagedDownload(unittest.TestCase):
    def test_labels_equal_asking_for_everything(self):
        games, reviews = simulated_games(150)
        for plan, series in fo.PLANS.items():
            con, steam = database(), FakeSteam(reviews)
            fo.download(con, games, plan, steam, quiet=True)
            got = fo.outcomes(con, games, plan)
            for name in series:
                truth = []
                for appid, date in games.itertuples(index=False):
                    job = fo.make_job(name, appid, date)
                    truth.append(sum(job.start <= c <= job.end and (s or name != fo.TOTAL_STEAM)
                                     for c, _, s in reviews[appid]) >= cfg.HIT_REVIEWS)
                self.assertEqual(got[f"hit_{name}"].tolist(), [float(t) for t in truth], name)
            self.assertGreater(got[f"hit_{fo.FIRST_SHORT}"].sum(), 0)
            self.assertLess(len(steam.asked), len(games) * len(series))
            self.assertEqual(fo.unresolved(con, games, plan), 0)

    def test_progress_text_does_not_reveal_requests(self):
        games, reviews = simulated_games(20)
        shown = io.StringIO()
        with contextlib.redirect_stderr(shown), contextlib.redirect_stdout(shown):
            fo.download(database(), games, "full", FakeSteam(reviews))
        self.assertIn("20/20", shown.getvalue())
        self.assertNotIn("req", shown.getvalue())

    def test_resume_asks_only_for_what_is_missing(self):
        games, reviews = simulated_games(30)
        con, steam = database(), FakeSteam(reviews)
        fo.download(con, games.head(10), "full", steam, quiet=True)
        first = len(steam.asked)
        fo.download(con, games.head(10), "full", steam, quiet=True)
        self.assertEqual(len(steam.asked), first)
        fo.download(con, games, "full", steam, quiet=True)
        self.assertEqual({q["appid"] for q in steam.asked[first:]}, set(range(11, 31)))

    def test_empty_answer_is_unresolved_not_zero(self):
        games, con = pd.DataFrame({"appid": [1], "release_date": ["2025-01-01"]}), database()
        fo.download(con, games, "full", FakeSteam({}), quiet=True)
        self.assertTrue(fo.outcomes(con, games, "full")[f"hit_{fo.TOTAL}"].isna().all())
        self.assertEqual(fo.unresolved(con, games, "full"), 1)

    def test_streaks_stop_the_run(self):
        games = pd.DataFrame({"appid": range(1, 21), "release_date": "2025-01-01"})
        for reviews, limit in (({}, fo.MAX_NO_DATA_IN_A_ROW),
                               (dict.fromkeys(range(1, 21), "broken"), fo.MAX_FAILED_IN_A_ROW)):
            steam = FakeSteam(reviews)
            with self.assertRaises(StopRun):
                fo.download(database(), games, "full", steam, quiet=True)
            self.assertEqual(len(steam.asked), limit)

    def test_rate_limit_ends_the_fast_pace(self):
        client = fo.PacedClient(cfg.FAST_REQUEST_INTERVAL_S)
        client.session = mock.Mock()
        client.session.get.return_value = mock.Mock(status_code=429, headers={})
        with self.assertRaises(Retryable):
            client._get_once("https://example.test", {})
        self.assertEqual(client.interval, cfg.REQUEST_INTERVAL_S)


class Pilot(unittest.TestCase):
    def setUp(self):
        games, reviews = simulated_games(60)
        launch = unix(datetime.fromisoformat(cfg.CYBERPUNK_DAILY_START))
        reviews[cfg.CYBERPUNK_APPID] = [(launch + i * DAY // 4, launch + i * DAY // 4 + i % 3 * 10 * DAY, True)
                                        for i in range(200)]
        self.reviews = reviews
        self.sample = games.assign(release_year=[2023] * 40 + [2024] * 20, stratum=["200+"] * 40 + ["0"] * 20)

    def checks(self, steam):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return {r["check"]: r["ok"] for r in fo.pilot(database(), steam, self.sample)}

    def test_passes_when_windows_use_the_creation_date(self):
        self.assertTrue(all(self.checks(FakeSteam(self.reviews)).values()))

    def test_fails_when_windows_use_the_edit_date(self):
        self.assertFalse(self.checks(FakeSteam(self.reviews, filter_on=1))["created_inside_window"])
        self.assertTrue(self.checks(FakeSteam(self.reviews))["some_edited_after_window"])

    def test_fails_when_unreviewed_games_give_empty_answers(self):
        for appid in self.sample.loc[self.sample["stratum"] == "0", "appid"]:
            self.reviews[appid] = None
        self.assertFalse(self.checks(FakeSteam(self.reviews))["unreviewed_games_return_a_number"])


def population(seed: int = 1) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    for year in range(2015, 2025):
        rows.append(pd.DataFrame({"release_year": year, "evidence": rng.choice(
            [0, 30, 150, 900], 3000, p=[0.15, 0.6, 0.1, 0.15])}))
    frame = pd.concat(rows, ignore_index=True)
    frame["appid"], frame["release_date"] = frame.index + 1, frame["release_year"].astype(str) + "-06-01"
    frame["stratum"] = stratum_of(frame["evidence"])
    chance = frame["evidence"].map({0: 0.0, 30: 0.002, 150: 0.05, 900: 0.6})
    frame["hit"] = (rng.random(len(frame)) < chance).astype(float)
    return frame


class Sampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = population()
        cls.sample = draw(cls.frame)

    def test_strata_edges(self):
        self.assertEqual(list(stratum_of(pd.Series([0, 1, 99, 100, 199, 200, 10**6]))),
                         ["0", "1-99", "1-99", "100-199", "100-199", "200+", "200+"])

    def test_same_sample_from_any_row_order(self):
        shuffled = self.frame.sample(frac=1, random_state=3)
        self.assertEqual(sample_sha(draw(shuffled)), sample_sha(self.sample))

    def test_design(self):
        self.assertTrue(self.sample["appid"].is_unique)
        self.assertAlmostEqual(self.sample["weight"].sum(), len(self.frame))
        early = self.sample[self.sample["release_year"] < 2024]
        self.assertTrue((early[early["stratum"] == "200+"].groupby("release_year").size() == 400).all())
        self.assertEqual((early["stratum"] == "1-99").sum(), 600)
        for stratum in ("200+", "100-199"):  # complete in 2024
            both = [(f["release_year"].eq(2024) & f["stratum"].eq(stratum)).sum() for f in (self.sample, self.frame)]
            self.assertEqual(*both)

    def test_yearly_share_matches_the_truth(self):
        drawn = self.sample.merge(self.frame[["appid", "hit"]], on="appid")
        got = yearly_share(drawn, self.frame, "hit").set_index("release_year")
        truth = self.frame.groupby("release_year")["hit"].mean()
        self.assertLess((got["hit_share"] - truth).abs().max(), 0.02)
        self.assertGreaterEqual(((got["low"] <= truth) & (truth <= got["high_if_missed"])).sum(), 9)

    def test_complete_year_has_no_sampling_error(self):
        year = self.frame[self.frame["release_year"] == 2024].assign(stratum="all")
        row = yearly_share(year, year, "hit").iloc[0]
        for column in ("low", "high", "high_if_missed"):
            self.assertAlmostEqual(row[column], year["hit"].mean())

    def test_unresolved_games_are_counted(self):
        drawn = self.sample.merge(self.frame[["appid", "hit"]], on="appid")
        drawn.loc[drawn["release_year"].eq(2020) & drawn["stratum"].eq("200+") & (drawn.index % 40 == 0), "hit"] = np.nan
        got = yearly_share(drawn, self.frame, "hit").set_index("release_year")
        self.assertGreater(got.loc[2020, "unresolved"], 0)
        self.assertTrue(got["hit_share"].notna().all())


if __name__ == "__main__":
    unittest.main()

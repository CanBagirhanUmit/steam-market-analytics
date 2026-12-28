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
from src.fetch_steam_api import JobFailed, Retryable, StopRun, unix
from src.outcome_sample import draw, order_key, sample_sha, stratum_of

DAY = 86_400


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


LAUNCH = unix(datetime.fromisoformat(cfg.CYBERPUNK_DAILY_START))
CONTROL = {cfg.CYBERPUNK_APPID: [(LAUNCH + i * DAY // 4, LAUNCH + i * DAY // 4 + i % 3 * 10 * DAY, True)
                                 for i in range(200)]}


class FakeSteam:
    """Answers GetAppReviews from a list of (created, updated, bought on Steam) per game.

    It is the store as well: a game without reviews data has a page only if it is in `on_sale`.
    """

    def __init__(self, reviews: dict, filter_on: int = 0, on_sale=(), stop_after=None):
        self.reviews, self.filter_on, self.asked = reviews, filter_on, []
        self.on_sale, self.stop_after, self.store_asked = set(on_sale), stop_after, []
        self.interval = cfg.FAST_REQUEST_INTERVAL_S

    @property
    def sent(self):
        return len(self.asked)

    def get(self, url, params, parse, notify):
        if url == cfg.STORE_URL:
            appid = params["appids"]
            self.store_asked.append(appid)
            found = self.reviews.get(appid) is not None or appid in self.on_sale
            return parse(FakeResponse({str(appid): {"success": found}})), 200, 1
        if self.stop_after is not None and self.sent >= self.stop_after:
            raise KeyboardInterrupt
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
    con.executescript(fo.OUTCOMES_SCHEMA)
    return con


def fetch(con, games, steam, plan="full", hours=0.0):
    """One run of the download, `hours` after the first."""
    at = datetime(2027, 1, 2, 12, tzinfo=timezone.utc) + timedelta(hours=hours)
    with mock.patch.object(fo, "now", return_value=at):
        fo.download(con, games, plan, steam, steam, quiet=True)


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
            fo.download(con, games, plan, steam, steam, quiet=True)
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
            fo.download(database(), games, "full", FakeSteam(reviews), FakeSteam(reviews))
        self.assertIn("20/20", shown.getvalue())
        self.assertNotIn("req", shown.getvalue())

    def test_resume_asks_only_for_what_is_missing(self):
        games, reviews = simulated_games(30)
        con, steam = database(), FakeSteam(reviews)
        fetch(con, games.head(10), steam)
        first = len(steam.asked)
        fetch(con, games.head(10), steam)
        self.assertEqual(len(steam.asked), first)
        fetch(con, games, steam)
        self.assertEqual({q["appid"] for q in steam.asked[first:]}, set(range(11, 31)))

    def test_empty_answer_is_unresolved_not_zero(self):
        games, con = pd.DataFrame({"appid": [1], "release_date": ["2025-01-01"]}), database()
        fetch(con, games, FakeSteam(dict(CONTROL)))
        self.assertTrue(fo.outcomes(con, games, "full")[f"hit_{fo.TOTAL}"].isna().all())
        self.assertEqual(fo.unresolved(con, games, "full"), 1)

    def test_streaks_stop_the_run(self):
        games = pd.DataFrame({"appid": range(1, 21), "release_date": "2025-01-01"})
        for reviews, limit in (({}, fo.MAX_NO_DATA_IN_A_ROW),
                               (dict.fromkeys(range(1, 21), "broken"), fo.MAX_FAILED_IN_A_ROW)):
            steam = FakeSteam(reviews)
            with self.assertRaises(StopRun):
                fetch(database(), games, steam)
            self.assertEqual(len(steam.asked), limit)

    def test_interrupted_download_with_many_unavailable_games_can_resume(self):
        """The stall found after the first pilot: eight empty games came first on every resume."""
        ids = sorted(range(1, 201), key=order_key)
        games = pd.DataFrame({"appid": ids, "release_date": "2020-06-01"})
        gone = set(ids[5:145:10])  # more than the breaker allows in a row
        self.assertGreater(len(gone), fo.MAX_NO_DATA_IN_A_ROW)
        reviews = {a: [] for a in ids if a not in gone} | CONTROL
        con = database()
        with self.assertRaises(KeyboardInterrupt):
            fetch(con, games, FakeSteam(reviews, stop_after=150))
        steam = FakeSteam(reviews)
        fetch(con, games, steam, hours=1)
        self.assertEqual([q["appid"] for q in steam.asked[:50]], ids[150:])  # never asked before: first
        self.assertEqual(set(fo.read_counts(con)), set(ids) - gone)
        self.assertEqual(fo.unresolved(con, games, "full"), len(gone))
        fetch(con, games, steam, hours=30)
        self.assertEqual((fo.unresolved(con, games, "full"), fo.unavailable(con)), (0, gone))

    def test_games_that_keep_failing_do_not_stall_the_rest(self):
        ids = sorted(range(1, 41), key=order_key)
        games = pd.DataFrame({"appid": ids, "release_date": "2020-06-01"})
        con, broken = database(), dict.fromkeys(ids[::4], "broken")
        reviews = {a: [] for a in ids} | CONTROL
        fetch(con, games, FakeSteam(reviews | broken))
        self.assertEqual(fo.unresolved(con, games, "full"), len(broken))
        self.assertEqual(fo.unavailable(con), set())
        one_recovers = FakeSteam(reviews | dict(list(broken.items())[:-1]))
        fetch(con, games, one_recovers, hours=30)  # the last in line is still reached
        self.assertEqual(fo.unresolved(con, games, "full"), len(broken) - 1)

    def test_rate_limit_ends_the_fast_pace(self):
        client = fo.PacedClient(cfg.FAST_REQUEST_INTERVAL_S)
        client.session = mock.Mock()
        client.session.get.return_value = mock.Mock(status_code=429, headers={})
        with self.assertRaises(Retryable):
            client._get_once("https://example.test", {})
        self.assertEqual(client.interval, cfg.REQUEST_INTERVAL_S)


class Unavailable(unittest.TestCase):
    """Never a zero, and never on the evidence of one bad moment."""

    def setUp(self):
        self.games = pd.DataFrame({"appid": [1, 2], "release_date": "2025-03-01"})
        self.reviews = {2: []} | CONTROL  # game 1 is gone, game 2 has a true zero
        self.con = database()

    def assert_status(self, unavailable: set, unresolved: int):
        self.assertEqual(fo.unavailable(self.con), unavailable)
        self.assertEqual(fo.unresolved(self.con, self.games, "full"), unresolved)

    def test_needs_two_days(self):
        steam = FakeSteam(self.reviews)
        for hours in (0, 1, 19.9):
            fetch(self.con, self.games, steam, hours=hours)
            self.assert_status(set(), 1)
        fetch(self.con, self.games, steam, hours=20)
        self.assert_status({1}, 0)
        asked = steam.sent
        fetch(self.con, self.games, steam, hours=50)
        self.assertEqual(steam.sent, asked)  # settled: not requested again

    def test_is_neither_a_zero_nor_a_flop(self):
        for hours in (0, 24):
            fetch(self.con, self.games, FakeSteam(self.reviews), hours=hours)
        got = fo.outcomes(self.con, self.games, "full").set_index("appid")
        self.assertEqual(got["unavailable"].tolist(), [True, False])
        self.assertTrue(got.loc[1, [f"n_{fo.TOTAL}", f"hit_{fo.TOTAL}"]].isna().all())
        self.assertEqual((got.loc[2, f"n_{fo.TOTAL}"], got.loc[2, f"hit_{fo.TOTAL}"]), (0, 0))

    def test_a_game_with_a_store_page_stays_unresolved(self):
        for hours in (0, 24, 48):
            fetch(self.con, self.games, FakeSteam(self.reviews, on_sale=[1]), hours=hours)
        self.assert_status(set(), 1)

    def test_failed_requests_are_no_evidence(self):
        for hours in (0, 24, 48):
            fetch(self.con, self.games, FakeSteam(self.reviews | {1: "broken"}), hours=hours)
        self.assert_status(set(), 1)

    def test_a_late_answer_counts(self):
        fetch(self.con, self.games, FakeSteam(self.reviews))
        fetch(self.con, self.games, FakeSteam(self.reviews | {1: []}), hours=24)
        self.assert_status(set(), 0)

    def test_an_outage_is_not_recorded(self):
        fetch(self.con, self.games, FakeSteam(self.reviews))
        with self.assertRaises(StopRun):
            fetch(self.con, self.games, FakeSteam({}), hours=24)  # empty for every game, the control included
        self.assert_status(set(), 1)
        self.assertEqual(self.con.execute("SELECT MAX(pass) FROM empty_answers").fetchone(), (2,))

    def test_a_database_from_before_the_rule(self):
        self.con.execute("DROP TABLE empty_answers")
        self.assertEqual(fo.unavailable(self.con), set())

    def test_only_a_clear_store_answer_counts(self):
        self.assertTrue(fo.parse_store(FakeResponse({"1": {"success": True}})))
        self.assertFalse(fo.parse_store(FakeResponse({"1": {"success": False}})))
        for body in (None, {}, {"1": None}, {"1": {}}, {"1": {"success": None}}):  # null = store rate limit
            with self.assertRaises(Retryable):
                fo.parse_store(FakeResponse(body))


class Pilot(unittest.TestCase):
    def setUp(self):
        games, self.reviews = simulated_games(60)
        self.reviews |= CONTROL
        self.sample = games.assign(release_year=[2023] * 40 + [2024] * 20, stratum=["200+"] * 40 + ["0"] * 20)

    def checks(self, steam):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return {r["check"]: r["ok"] for r in fo.pilot(steam, steam, self.sample)}

    def test_passes_when_windows_use_the_creation_date(self):
        self.assertTrue(all(self.checks(FakeSteam(self.reviews)).values()))

    def test_fails_when_windows_use_the_edit_date(self):
        self.assertFalse(self.checks(FakeSteam(self.reviews, filter_on=1))["created_inside_window"])
        self.assertTrue(self.checks(FakeSteam(self.reviews))["some_edited_after_window"])

    def silent(self):
        return self.sample.loc[self.sample["stratum"] == "0", "appid"].tolist()

    def test_one_game_gone_from_steam_does_not_fail_it(self):
        self.reviews[self.silent()[3]] = None  # as app 2624050 in the first pilot
        self.assertTrue(all(self.checks(FakeSteam(self.reviews)).values()))

    def test_fails_on_an_empty_answer_for_a_game_on_sale(self):
        appid = self.silent()[3]
        self.reviews[appid] = None
        self.assertFalse(self.checks(FakeSteam(self.reviews, on_sale=[appid]))["empty_answers_are_unavailable_games"])

    def test_fails_without_a_single_true_zero(self):
        for appid in self.silent():
            self.reviews[appid] = [(LAUNCH, LAUNCH, True)]
        self.assertFalse(self.checks(FakeSteam(self.reviews))["unreviewed_games_return_zero"])

    def test_stops_when_every_answer_is_empty(self):
        for appid in self.silent():
            self.reviews[appid] = None
        with self.assertRaises(StopRun):
            self.checks(FakeSteam(self.reviews))

    def test_every_run_sends_live_requests(self):
        """A second pilot once found its 200 games stored, so the pace check sent nothing and passed."""
        trial = set(self.sample.loc[self.sample["release_year"] < 2024, "appid"])
        sent = []
        for _ in range(2):
            steam = FakeSteam(self.reviews)
            with mock.patch.object(cfg, "OUTCOMES_DB_PATH", None):  # any use of the project's database fails
                self.assertTrue(self.checks(steam)["fast_pace"])
            self.assertLessEqual(trial, {q["appid"] for q in steam.asked[-steam.sent + 22:]})
            sent.append(steam.sent)
        self.assertEqual(*sent)

    def test_pace_is_not_allowed_without_requests(self):
        real = fo.download

        def cached(con, games, plan, *clients, **options):
            if plan == "full":  # the unreviewed games; the pace trial then sends nothing
                real(con, games, plan, *clients, **options)
        with mock.patch.object(fo, "download", cached):
            checks = self.checks(FakeSteam(self.reviews))
        self.assertFalse(checks.pop("fast_pace"))
        self.assertTrue(all(checks.values()))

    def test_client_counts_every_attempt(self):
        client = fo.PacedClient(0.0)
        client.session = mock.Mock()
        client.session.get.return_value = mock.Mock(status_code=200, headers={})
        for _ in range(3):
            client._get_once("https://example.test", {})
        self.assertEqual(client.sent, 3)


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
        gone = yearly_share(drawn.assign(unavailable=drawn["hit"].isna()), self.frame, "hit").set_index("release_year")
        self.assertEqual(gone.loc[2020, "unavailable"], got.loc[2020, "unresolved"])
        self.assertEqual(gone["unresolved"].sum(), 0)


if __name__ == "__main__":
    unittest.main()

"""The 2015-2024 equal-time trend, its comparison and its app tables. Synthetic data and committed
files only; no network, no database.

Usage (from the project root):
    .venv/Scripts/python.exe -m unittest discover -s tests
"""

import ast
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src import config as cfg
from src import equal_time_2015_2024 as eq
from src.outcome_sample import draw, stratum_of

YEARS = list(range(2015, 2025))
GAMES = 6000  # per year; enough for more than 400 in the top group, so 2015-2023 are really sampled


def population(seed: int = 5) -> pd.DataFrame:
    """Every game, with a true first-year hit that is never above the lifetime hit."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"release_year": np.repeat(YEARS, GAMES)})
    evidence = rng.choice([0, 30, 150, 900], len(frame), p=[0.15, 0.6, 0.1, 0.15])
    frame = frame.assign(appid=frame.index + 1, release_date=frame["release_year"].astype(str) + "-10-01",
                         evidence=evidence, stratum=stratum_of(pd.Series(evidence)))
    frame["lifetime_hit"] = (evidence == 900).astype(int)
    frame["hit"] = ((evidence == 900) & (rng.random(len(frame)) < 0.5)).astype(float)
    return frame


class Trend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = population()
        cls.sample = draw(cls.frame).merge(cls.frame[["appid", "hit", "lifetime_hit"]], on="appid").assign(
            unavailable=False)
        cls.table = eq.trend(cls.sample, cls.frame, "hit").set_index("release_year")

    def without(self, picked: pd.Series) -> pd.DataFrame:
        """The sample with some games unavailable."""
        return self.sample.assign(hit=self.sample["hit"].mask(picked), unavailable=picked)

    def pick(self, year: int, stratum: str) -> pd.Series:
        rows = self.sample["release_year"].eq(year) & self.sample["stratum"].eq(stratum)
        return rows & rows.cumsum().eq(1)

    def test_weighted_share_matches_the_truth_and_a_raw_sample_mean_does_not(self):
        truth = self.frame.groupby("release_year")["hit"].mean()
        self.assertLess((self.table["hit_share"] - truth).abs().max(), 0.012)
        self.assertTrue((self.table["high"] - self.table["low"]).loc[:2023].gt(0.005).all())
        inside = self.table["low"].le(truth + 1e-9) & truth.le(self.table["high"] + 1e-9)  # 2024 is complete
        self.assertGreaterEqual(inside.sum(), 8)
        raw = self.sample[self.sample["release_year"] < 2024].groupby("release_year")["hit"].mean()
        self.assertGreater((raw - truth[raw.index]).min(), 0.1)

    def test_share_equals_the_mean_under_the_design_weights(self):
        year = self.sample[self.sample["release_year"] == 2024]
        self.assertAlmostEqual(self.table.loc[2024, "hit_share"], np.average(year["hit"], weights=year["weight"]))

    def test_interval_covers_repeated_samples(self):
        """Two strata sampled at random from a known year: about 95% of the intervals hold the truth."""
        year = self.frame[self.frame["release_year"] == 2020]
        truth, inside, runs = year["hit"].mean(), 0, 300
        for seed in range(runs):
            drawn = year.sample(frac=1, random_state=seed).groupby("stratum").head(150).assign(unavailable=False)
            row = eq.trend(drawn, year, "hit").iloc[0]
            inside += row["low"] <= truth <= row["high"]
        self.assertGreater(inside / runs, 0.90)
        self.assertLess(inside / runs, 0.99)

    def test_lifetime_share_uses_every_game(self):
        pd.testing.assert_series_equal(self.table["lifetime_hit_share"],
                                       self.frame.groupby("release_year")["lifetime_hit"].mean(), check_names=False)

    def test_no_unavailable_games_no_bounds(self):
        for column in ("if_unavailable_flops", "if_unavailable_hits"):
            np.testing.assert_allclose(self.table[column], self.table["hit_share"])

    def test_unavailable_game_moves_only_its_own_year(self):
        table = eq.trend(self.without(self.pick(2019, "200+")), self.frame, "hit").set_index("release_year")
        self.assertEqual((table["unavailable"].sum(), table.loc[2019, "unavailable"]), (1, 1))
        width = table["if_unavailable_hits"] - table["if_unavailable_flops"]
        rows = self.frame["release_year"].eq(2019) & self.frame["stratum"].eq("200+")
        self.assertAlmostEqual(width[2019], rows.sum() / GAMES / 400)
        np.testing.assert_allclose(width.drop(2019), 0, atol=1e-12)
        self.assertTrue(table.loc[2019, "if_unavailable_flops"] <= table.loc[2019, "hit_share"]
                        <= table.loc[2019, "if_unavailable_hits"])

    def test_unavailable_game_in_a_shared_group_moves_2015_to_2023_but_not_2024(self):
        table = eq.trend(self.without(self.pick(2018, "1-99")), self.frame, "hit").set_index("release_year")
        width = table["if_unavailable_hits"] - table["if_unavailable_flops"]
        self.assertTrue((width.loc[:2023] > 0).all())
        self.assertAlmostEqual(width[2024], 0)

    def test_an_unavailable_game_is_not_a_flop(self):
        hits = self.sample["release_year"].eq(2024) & self.sample["hit"].eq(0) & self.sample["stratum"].eq("200+")
        table = eq.trend(self.without(hits), self.frame, "hit").set_index("release_year")
        self.assertGreater(table.loc[2024, "hit_share"], self.table.loc[2024, "hit_share"])
        self.assertAlmostEqual(table.loc[2024, "if_unavailable_flops"], self.table.loc[2024, "hit_share"])

    def test_unresolved_games_stop_it(self):
        sample = self.sample.assign(hit=self.sample["hit"].mask(self.pick(2020, "200+")))
        with self.assertRaisesRegex(SystemExit, "unresolved"):
            eq.trend(sample, self.frame, "hit")

    def test_2025_stops_it(self):
        later = self.frame.head(3).assign(release_year=cfg.BLIND_YEAR)
        for sample, frame in ((self.sample, pd.concat([self.frame, later])),
                              (pd.concat([self.sample, later.assign(unavailable=False)]), self.frame)):
            with self.assertRaisesRegex(SystemExit, "2025"):
                eq.trend(sample, frame, "hit")

    def test_hits_in_the_low_groups_are_counted(self):
        sample = self.without(self.pick(2018, "0"))
        rows = {r["measure"]: r["value"] for r in eq.low_groups(sample, "hit")}
        low = sample[sample["stratum"].isin(["0", "1-99"])]
        self.assertEqual(rows, {"low_group_games": len(low) - 1, "low_group_hits": low["hit"].sum()})


class Comparison(unittest.TestCase):
    def table(self):
        return pd.DataFrame({"release_year": [2015, 2024], "hit_share": [0.10, 0.06], "low": [0.07, 0.02],
                             "high": [0.13, 0.10], "if_unavailable_flops": [0.09, 0.05],
                             "if_unavailable_hits": [0.11, 0.08], "lifetime_hit_share": [0.25, 0.05]})

    def test_change_interval_and_bounds(self):
        rows = pd.DataFrame(eq.compare(self.table())).set_index("measure")
        self.assertAlmostEqual(rows.loc["lifetime_change", "value"], -0.20)
        np.testing.assert_allclose(rows.loc["equal_time_change"].astype(float), [-0.04, -0.09, 0.01])  # 3-4-5
        np.testing.assert_allclose(rows.loc["equal_time_change_unavailable_bounds"].astype(float),
                                   [-0.04, -0.06, -0.01])
        np.testing.assert_allclose(rows.loc["part_of_fall_not_in_equal_time"].astype(float), [0.8, 0.55, 1.05])

    def test_2024_labels_count_only_games_the_catalog_misses(self):
        sample = pd.DataFrame({
            "appid": range(6), "release_year": [2024] * 5 + [2023], "stratum": "200+",
            "release_date": ["2024-03-01", "2024-09-01", "2024-12-31", "2024-10-01", "2024-10-01", "2023-10-01"],
            "hit_total_365_all": [1.0, 1, 1, 1, 0, np.nan], "lifetime_hit": [0, 0, 0, 1, 1, 0]})
        rows = {r["measure"]: r["value"] for r in eq.labels_2024(sample, sample)}
        self.assertEqual((rows["catalog_misses_2024"], rows["catalog_misses_2024_sep_to_dec"]), (3, 2))
        self.assertAlmostEqual(rows["total_by_day_365_share_2024"], 0.8)


class Guards(unittest.TestCase):
    def test_module_never_uses_2025_games_or_the_network(self):
        tree = ast.parse((cfg.ROOT / "src" / "equal_time_2015_2024.py").read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(names & {"blind_games", "BLIND_PREDICTIONS_PATH", "BLIND_FEATURES_PATH", "download",
                                  "requests", "Client", "PacedClient"})

    def test_nothing_is_read_if_the_2025_record_is_not_intact(self):
        with mock.patch.object(eq, "require_blind_record", side_effect=SystemExit("changed")), \
                mock.patch.object(eq, "load", side_effect=AssertionError("read before the gate")), \
                self.assertRaisesRegex(SystemExit, "changed"):
            eq.main()


class AppTables(unittest.TestCase):
    """The committed tables, and what the page makes of them."""

    @classmethod
    def setUpClass(cls):
        cls.data, cls.summary = pd.read_csv(eq.TREND_CSV), pd.read_csv(eq.SUMMARY_CSV).set_index("measure")

    def test_2015_to_2024_in_both_windows(self):
        for _, rows in self.data.groupby("window_days"):
            self.assertEqual(rows["release_year"].tolist(), YEARS)
        self.assertEqual(set(self.data["window_days"]), {365, 90})
        self.assertFalse(self.data.isna().any().any())

    def test_every_sampled_game_is_accounted_for(self):
        main = self.data[self.data["window_days"] == 365]
        self.assertEqual((main["sampled"].sum(), main["unresolved"].sum(), main["unavailable"].sum()), (8516, 0, 17))
        self.assertEqual(main.set_index("release_year").loc[2024, ["sampled", "unavailable"]].tolist(), [3116, 11])

    def test_page_shows_the_result_and_hides_2025(self):
        from views import common, market
        extra = self.data.tail(1).assign(release_year=2025, window_days=365)
        with mock.patch.object(market, "table", return_value=pd.concat([self.data, extra])):
            self.assertEqual(market.equal_time()["release_year"].tolist(), YEARS)
        common.table.clear()
        app = AppTest.from_string("from views import market\nmarket.supply()", default_timeout=120).run()
        self.assertFalse(app.exception)
        shown = {m.label: m.value for m in app.metric}
        value = self.summary["value"]
        self.assertEqual(shown["2015 to 2024, first 365 days"], f"{value['equal_time_change'] * 100:+.1f} pts")
        self.assertEqual(shown["2015 to 2024, all reviews to date"], f"{value['lifetime_change'] * 100:+.1f} pts")
        text = " ".join(m.value for m in app.markdown)
        self.assertIn("17 sampled games are unavailable", text)
        self.assertIn("8,516 of 73,368 games", text)


if __name__ == "__main__":
    unittest.main()

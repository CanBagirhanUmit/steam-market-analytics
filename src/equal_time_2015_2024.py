"""Hit share of 2015-2024 releases with equal time to collect reviews, next to the lifetime share.

Usage (from the project root, after src.fetch_outcomes for 2015-2023 and 2024):
    .venv/Scripts/python.exe -m src.equal_time_2015_2024

Reads steam.db and outcomes_api.db, both read-only, and sends no request. Writes two small tables to
outputs/app_data/. The estimator is yearly_share() of src.equal_time, which is locked by the 2025
predictions; this module only leaves 2025 out and adds the comparison and the bounds.

2025 is never read here. src.equal_time adds it after the blind test is scored.
"""

import sqlite3

import numpy as np
import pandas as pd

from src import config as cfg
from src.build_warehouse import Audit
from src.equal_time import yearly_share
from src.fetch_outcomes import FIRST_LONG, FIRST_SHORT, GROUPS, TOTAL, outcomes
from src.outcome_sample import load_sample
from src.prereg import require_blind_record
from src.retention_features import print_audit, write_csv

FIRST, LAST = cfg.OUTCOME_SAMPLE_YEARS[0], 2024
TREND_CSV = cfg.APP_DATA_DIR / "equal_time_2015_2024.csv"
SUMMARY_CSV = cfg.APP_DATA_DIR / "equal_time_summary.csv"


def trend(sample: pd.DataFrame, frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Equal-time share per year, its bounds for unavailable games, and the lifetime share.

    `frame` holds every game with `lifetime_hit`, so the lifetime share has no sampling error. The
    bounds count every unavailable game in the sample as a flop, then as a hit, with its full weight.
    A game in a stratum that 2015-2023 share moves all nine years.
    """
    if frame["release_year"].max() >= cfg.BLIND_YEAR or sample["release_year"].max() >= cfg.BLIND_YEAR:
        raise SystemExit("2025 must not enter this analysis")
    gone = sample["unavailable"] & sample[column].isna()
    if (sample[column].isna() & ~gone).any():
        raise SystemExit("some games are unresolved: finish the download first")
    out = yearly_share(sample, frame, column)
    for name, value in (("if_unavailable_flops", 0.0), ("if_unavailable_hits", 1.0)):
        filled = sample.assign(**{column: sample[column].mask(gone, value)})
        out[name] = yearly_share(filled, frame, column)["hit_share"]
    out["lifetime_hit_share"] = out["release_year"].map(frame.groupby("release_year")["lifetime_hit"].mean())
    return out


def compare(table: pd.DataFrame) -> list[dict]:
    """Change from the first to the last year under both measures.

    The two years share no stratum rate, so their errors are independent.
    """
    first, last = (table.set_index("release_year").loc[y] for y in (FIRST, LAST))
    lifetime = last["lifetime_hit_share"] - first["lifetime_hit_share"]
    equal = last["hit_share"] - first["hit_share"]
    half = np.hypot(first["high"] - first["hit_share"], last["high"] - last["hit_share"])
    return [
        {"measure": "lifetime_change", "value": lifetime},
        {"measure": "equal_time_change", "value": equal, "low": equal - half, "high": equal + half},
        {"measure": "equal_time_change_unavailable_bounds", "value": equal,
         "low": last["if_unavailable_flops"] - first["if_unavailable_hits"],
         "high": last["if_unavailable_hits"] - first["if_unavailable_flops"]},
        {"measure": "part_of_fall_not_in_equal_time", "value": 1 - equal / lifetime,
         "low": 1 - (equal - half) / lifetime, "high": 1 - (equal + half) / lifetime}]


def labels_2024(sample: pd.DataFrame, frame: pd.DataFrame) -> list[dict]:
    """What else separates the two measures, visible in 2024 only.

    The count of all reviews by day 365 adds Early Access reviews. Games that pass 500 there but not
    in the catalog show that some catalog counts are older than the game's first year.
    """
    late, column = sample[sample["release_year"] == LAST], f"hit_{TOTAL}"
    share = yearly_share(late, frame[frame["release_year"] == LAST], column)["hit_share"].iloc[0]
    missed = late[(late[column] == 1) & (late["lifetime_hit"] == 0)]
    autumn = missed["release_date"].str[5:7].astype(int) >= 9
    return [{"measure": "total_by_day_365_share_2024", "value": share},
            {"measure": "catalog_misses_2024", "value": len(missed)},
            {"measure": "catalog_misses_2024_sep_to_dec", "value": autumn.sum()}]


def low_groups(sample: pd.DataFrame, column: str) -> list[dict]:
    """The games with fewer than 100 reviews in the catalog, where a missed rare hit would weigh most."""
    known = sample.loc[sample["stratum"].isin(tuple(cfg.OUTCOME_SAMPLE_POOLED)) & sample[column].notna(), column]
    return [{"measure": "low_group_games", "value": len(known)}, {"measure": "low_group_hits", "value": known.sum()}]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sample with outcomes, frame), both with the catalog's lifetime hit label."""
    sample, frame = load_sample()  # stops unless this is the pre-registered sample
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        lifetime = pd.read_sql("SELECT appid, reached_hit AS lifetime_hit FROM app_metrics", con)
    finally:
        con.close()
    late = sample["release_year"] == LAST
    con = sqlite3.connect(f"{cfg.OUTCOMES_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        drawn = pd.concat([outcomes(con, sample[~late], GROUPS["2015-2023"]),
                           outcomes(con, sample[late], GROUPS["2024"])], ignore_index=True)
    finally:
        con.close()
    return tuple(t.merge(lifetime, on="appid", validate="one_to_one") for t in (drawn, frame))


def main() -> None:
    require_blind_record()  # the 2025 predictions were locked before any of these outcomes was fetched
    sample, frame = load()
    tables = {days: trend(sample, frame, f"hit_{series}") for series, days in
              ((FIRST_LONG, cfg.OUTCOME_LONG_DAYS), (FIRST_SHORT, cfg.OUTCOME_SHORT_DAYS))}
    main_table = tables[cfg.OUTCOME_LONG_DAYS]
    summary = pd.DataFrame(compare(main_table) + labels_2024(sample, frame)
                           + low_groups(sample, f"hit_{FIRST_LONG}"))

    audit = Audit()
    published = pd.read_csv(cfg.APP_DATA_DIR / "kpi_yearly_market.csv").set_index("release_year")["hit_share"]
    gap = (main_table.set_index("release_year")["lifetime_hit_share"] - published).abs().max()
    audit.check("equal_time", "lifetime_gap_to_published", gap < 6e-5, gap, "against kpi_yearly_market.csv")
    audit.check("equal_time", "years", list(main_table["release_year"]) == list(range(FIRST, LAST + 1)),
                len(main_table), f"{FIRST} to {LAST}; 2025 is never read")
    gap = abs(sample["weight"].sum() - len(frame))
    audit.check("equal_time", "weights_sum_to_every_game", gap < 1e-6, gap, f"{len(frame):,} games")
    audit.info("equal_time", "sampled", len(sample), "games")
    audit.info("equal_time", "unavailable", sample["unavailable"].sum(), "games")
    nested = (tables[cfg.OUTCOME_SHORT_DAYS]["hit_share"] <= main_table["hit_share"]).all()
    audit.check("equal_time", "short_window_not_above_long", nested, int(nested))
    print_audit(audit)  # stops before anything is written if a check failed

    result = pd.concat([t.assign(window_days=days) for days, t in tables.items()], ignore_index=True)
    write_csv(result.round(5), TREND_CSV)
    write_csv(summary.round(5), SUMMARY_CSV)
    print(result.round(4).to_string(index=False))
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

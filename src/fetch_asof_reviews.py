"""Validate the external CSVs, then fetch the review counts Session 3 needs into steam_api.db.

Usage (from the project root):
    .venv/Scripts/python.exe -m src.fetch_asof_reviews --smoke    # 22 requests, under a minute
    .venv/Scripts/python.exe -m src.fetch_asof_reviews            # everything, about 6-10 minutes
    .venv/Scripts/python.exe -m src.fetch_asof_reviews --status   # validation and progress only

Three series: reviews of every ground-truth game up to its as_of_date (Steam purchases, then all
purchases), daily Cyberpunk 2077 counts around its major updates, and the review languages in
the Patch 1.5 window, which a sales halt disrupted. Requests, retries and checkpoints are those of src.fetch_steam_api: after an interruption, run the same command again.
"""

import argparse
import sqlite3
from datetime import datetime, timedelta
from urllib.parse import urlparse

import pandas as pd

from src import config as cfg
from src.build_warehouse import Audit
from src.fetch_steam_api import (SCHEMA, Client, Job, StopRun, pending_jobs, review_jobs, run,
                                 unix)
from src.retention_features import print_audit

SCOPES = {"pc_only", "multi_pc_console"}
OFFICIAL_HOSTS = {"www.capcom.co.jp", "www.cdprojekt.com"}
ASOF_SERIES = {"asof_steam": cfg.PURCHASE_STEAM, "asof_all": cfg.PURCHASE_ALL}
EVENT_SERIES = "cp_event_daily"
SMOKE_ASOF_GAMES = 5
GROUND_TRUTH_COLUMNS = ["appid", "game_title", "publisher", "release_year",
                        "official_units_millions", "platform_scope", "as_of_date", "source_url"]
QUARTERLY_COLUMNS = ["period", "date_marker", "milestone_event", "official_revenue_pln_m",
                     "official_net_profit_pln_m", "cumulative_cp2077_units_m", "notes",
                     "source_url"]


# ---------------------------------------------------------------- external files

def official(urls: pd.Series) -> pd.Series:
    parts = urls.fillna("").map(urlparse)
    return parts.map(lambda u: u.scheme == "https" and u.hostname in OFFICIAL_HOSTS)


def load_ground_truth(audit: Audit) -> pd.DataFrame:
    """Ground-truth rows joined to the catalog; every problem becomes a failed check."""
    truth = pd.read_csv(cfg.GROUND_TRUTH_CSV, encoding="utf-8-sig")
    if list(truth.columns) != GROUND_TRUTH_COLUMNS:
        raise SystemExit(f"unexpected columns in {cfg.GROUND_TRUTH_CSV.name}")

    def check(metric, bad, note=""):
        audit.check("ground_truth", metric, int(bad) == 0, int(bad), note)

    as_of = pd.to_datetime(truth["as_of_date"], format="%Y-%m-%d", errors="coerce")
    check("null_cells", truth.isna().sum().sum())
    check("duplicate_appids", truth["appid"].duplicated().sum())
    check("unknown_platform_scope", (~truth["platform_scope"].isin(SCOPES)).sum())
    check("non_positive_units", (~(truth["official_units_millions"] > 0)).sum())
    check("bad_or_future_as_of", (~(as_of <= cfg.SNAPSHOT_DATE)).sum())
    check("unofficial_sources", (~official(truth["source_url"])).sum())

    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        catalog = pd.read_sql("SELECT appid, name AS steam_name, release_date AS "
                              "steam_release_date, list_price_est, total_reviews AS "
                              "reviews_catalog FROM v_outcome_games", con)
    finally:
        con.close()
    joined = truth.merge(catalog, on="appid", how="left", validate="m:1")
    check("outside_review_scope", joined["steam_name"].isna().sum(),
          f"released by {cfg.OUTCOME_CUTOFF}")
    check("missing_price_or_reviews",
          (~((joined["list_price_est"] > 0) & (joined["reviews_catalog"] > 0))).sum())
    check("as_of_before_steam_release", (as_of < pd.to_datetime(joined["steam_release_date"])).sum())
    audit.info("ground_truth", "rows", len(truth))
    audit.info("ground_truth", "pc_only_rows", (truth["platform_scope"] == "pc_only").sum())
    return joined


def load_cdpr(audit: Audit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(quarterly financial rows, dated event and sales-disclosure rows)."""
    table = pd.read_csv(cfg.CDPR_CSV, encoding="utf-8-sig")
    if list(table.columns) != QUARTERLY_COLUMNS:
        raise SystemExit(f"unexpected columns in {cfg.CDPR_CSV.name}")

    def check(metric, bad, note=""):
        audit.check("cdpr", metric, int(bad) == 0, int(bad), note)

    dates = pd.to_datetime(table["date_marker"], format="%Y-%m-%d", errors="coerce")
    check("bad_dates", dates.isna().sum())
    periods = dates.dt.to_period("Q").astype(str)
    check("period_disagrees_with_date", (periods != table["period"]).sum())
    check("unofficial_sources", (~official(table["source_url"])).sum())

    is_event = table["milestone_event"].notna()
    quarters = table[~is_event].copy()
    events = table[is_event].sort_values("date_marker").copy()
    # RED segment revenue keeps one basis across the 2025Q4 change that removed GOG.
    quarters["red_segment_revenue_pln_m"] = pd.to_numeric(
        quarters["notes"].str.extract(r"red_segment_revenue_pln_m=([\d.]+)")[0])
    quarters["basis"] = quarters["notes"].str.extract(r"basis=(\w+)")[0]
    quarters["is_derived"] = quarters["notes"].str.contains("derived=").astype(int)
    money = ["official_revenue_pln_m", "official_net_profit_pln_m", "red_segment_revenue_pln_m"]
    check("quarters_missing_financials", quarters[money + ["basis"]].isna().any(axis=1).sum())
    check("segment_above_group_revenue", (quarters["red_segment_revenue_pln_m"]
                                          > quarters["official_revenue_pln_m"] + 1e-6).sum())
    expected = [str(p) for p in pd.period_range(quarters["period"].min(),
                                                quarters["period"].max(), freq="Q")]
    check("missing_or_repeated_quarters", int(sorted(quarters["period"]) != expected))
    units = events["cumulative_cp2077_units_m"].dropna()
    check("falling_cumulative_units", (units.diff() < 0).sum())
    anchors = {d for pair in cfg.CYBERPUNK_EVENTS.values() for d in pair}
    check("event_anchors_not_in_csv", len(anchors - set(events["date_marker"])))
    audit.info("cdpr", "quarter_rows", len(quarters))
    audit.info("cdpr", "event_rows", len(events))
    return quarters.sort_values("period").reset_index(drop=True), events.reset_index(drop=True)


# ---------------------------------------------------------------- job list

def asof_jobs(truth: pd.DataFrame) -> list[Job]:
    start = unix(datetime.fromisoformat(cfg.ASOF_REVIEWS_START))
    return [Job(f"{series}:{row.appid}:{row.as_of_date}", "reviews", int(row.appid), series, start,
                unix(datetime.fromisoformat(row.as_of_date) + timedelta(days=1)) - 1,
                purchase_type=purchase)
            for row in truth.itertuples() for series, purchase in ASOF_SERIES.items()]


def event_days(first: str, last: str) -> list[datetime]:
    pad = timedelta(days=cfg.EVENT_WINDOW_DAYS)
    return [d.to_pydatetime() for d in
            pd.date_range(datetime.fromisoformat(first) - pad,
                          datetime.fromisoformat(last) + pad - timedelta(days=1))]


def halt_phases() -> dict[str, tuple[datetime, datetime]]:
    """The Patch 1.5 window split at the sales halt: phase -> [first day, day after the last)."""
    first, last = cfg.CYBERPUNK_EVENTS[cfg.SALES_HALT_EVENT]
    days = event_days(first, last)
    patch, halt = datetime.fromisoformat(last), datetime.fromisoformat(cfg.SALES_HALT_DATE)
    return {"before": (days[0], datetime.fromisoformat(first)),
            "after_until_sales_halt": (patch, halt),
            "after_sales_halt": (halt, days[-1] + timedelta(days=1))}


def language_jobs() -> list[Job]:
    return [Job(f"cp_language:{language}:{start:%Y-%m-%d}:{stop:%Y-%m-%d}", "reviews",
                cfg.CYBERPUNK_APPID, f"cp_language_{language}", unix(start), unix(stop) - 1,
                language=language)
            for language in cfg.SPIKE_LANGUAGES for start, stop in halt_phases().values()]


def session3_jobs(truth: pd.DataFrame, smoke: bool) -> list[Job]:
    jobs = asof_jobs(truth.head(SMOKE_ASOF_GAMES) if smoke else truth)
    for first, last in cfg.CYBERPUNK_EVENTS.values():
        days = event_days(first, last)
        if smoke:  # the day before the first anchor and the day of the last one
            days = [datetime.fromisoformat(first) - timedelta(days=1), datetime.fromisoformat(last)]
        for day in days:
            jobs += review_jobs(cfg.CYBERPUNK_APPID, EVENT_SERIES, day, day + timedelta(days=1))
    if not smoke:
        jobs += language_jobs()
    assert len({j.job_id for j in jobs}) == len(jobs), "duplicate job ids"
    return jobs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="a few games and days only")
    parser.add_argument("--status", action="store_true", help="validate, show progress and exit")
    args = parser.parse_args(argv)
    if not cfg.API_DB_PATH.exists():
        raise SystemExit("steam_api.db not found; run Session 2 first")

    audit = Audit()
    truth = load_ground_truth(audit)
    load_cdpr(audit)
    print_audit(audit)  # stops here if any check failed

    con = sqlite3.connect(cfg.API_DB_PATH, timeout=30)
    try:
        con.executescript(SCHEMA)
        jobs = session3_jobs(truth, args.smoke)
        todo = pending_jobs(con, jobs)
        print(f"{len(jobs) - len(todo):,} of {len(jobs):,} requests already done; "
              f"{len(todo):,} to go (at least {len(todo) * cfg.REQUEST_INTERVAL_S / 60:.1f} min)")
        if args.status:
            return
        stopped = None
        try:
            run(con, todo, Client())
        except KeyboardInterrupt:
            stopped = "interrupted"
        except StopRun as exc:
            stopped = str(exc)
        left = len(pending_jobs(con, jobs))
        if stopped or left:
            raise SystemExit(f"[STOPPED] {stopped or 'some requests failed'}; {left:,} requests "
                             "left. Progress is saved: run the same command again to resume.")
        print(f"[OK] all {len(jobs):,} Session 3 requests are stored in steam_api.db")
    finally:
        con.close()


if __name__ == "__main__":
    main()

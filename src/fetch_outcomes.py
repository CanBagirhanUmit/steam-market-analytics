"""Fetch equal-time review counts into outcomes_api.db, game by game.

Usage (from the project root, in this order):
    .venv/Scripts/python.exe -m src.fetch_outcomes --pilot            # before the predictions
    .venv/Scripts/python.exe -m src.fetch_outcomes --group 2015-2023
    .venv/Scripts/python.exe -m src.fetch_outcomes --group 2024
    .venv/Scripts/python.exe -m src.fetch_outcomes --group 2025       # from 2 January 2027
    .venv/Scripts/python.exe -m src.fetch_outcomes --status           # progress only, no requests

Add --fast for 0.5 s between requests; it needs a clean pilot, and the first rate limit or server
error returns to 0.8 s. After an interruption, run the same command again.

Shorter windows are requested only for games that reach 500 reviews in the longer one. A window
inside another cannot hold more reviews, so skipping the rest changes no hit label. Progress
counts games, never requests or outcomes, because the number of requests would reveal the hits.
"""

import argparse
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config as cfg
from src.fetch_steam_api import (MAX_FAILED_IN_A_ROW, MAX_NO_DATA_IN_A_ROW, SCHEMA, Client, Job,
                                 JobFailed, Retryable, StopRun, parse_reviews, read_json,
                                 request_for, save, unix)
from src.outcome_sample import load_sample, order_key
from src.prereg import RULE_FILES, require_blind_record, require_committed

TOTAL, FIRST_LONG = "total_365_all", "first_365_all"
FIRST_SHORT, TOTAL_STEAM = "first_90_all", "total_365_steam"
# Per plan: series -> the longer or wider series that must reach 500 reviews first.
PLANS = {"full": {TOTAL: None, FIRST_LONG: TOTAL, TOTAL_STEAM: TOTAL, FIRST_SHORT: FIRST_LONG},
         "trend": {FIRST_LONG: None, FIRST_SHORT: FIRST_LONG}}
PILOT_WEEK_AFTER_LAUNCH = 28
GROUPS = {"2015-2023": "trend", "2024": "full", "2025": "full"}


# ---------------------------------------------------------------- windows and stages

def window(series: str, release_date: str) -> tuple[datetime, datetime]:
    """[start, stop) in UTC. Every window is closed, so repeated requests agree."""
    release = datetime.fromisoformat(release_date)
    days = cfg.OUTCOME_SHORT_DAYS if series == FIRST_SHORT else cfg.OUTCOME_LONG_DAYS
    if series in (TOTAL, TOTAL_STEAM):  # includes Early Access reviews, like the model's label
        start = datetime.fromisoformat(cfg.ASOF_REVIEWS_START)
    else:
        start = release - timedelta(days=cfg.OUTCOME_EARLY_DAYS)
    return start, release + timedelta(days=days)


def make_job(series: str, appid: int, release_date: str) -> Job:
    start, stop = window(series, release_date)
    scope = cfg.PURCHASE_STEAM if series == TOTAL_STEAM else cfg.PURCHASE_ALL
    return Job(f"{series}:{appid}", "reviews", int(appid), series, unix(start), unix(stop) - 1,
               purchase_type=scope)


def next_series(have: dict, plan: str) -> str | None:
    """The next count a game needs, or None when every label is settled."""
    for series, parent in PLANS[plan].items():
        if series not in have and (parent is None or have.get(parent, 0) >= cfg.HIT_REVIEWS):
            return series
    return None


def hit(have: dict, series: str, plan: str, reviews: int = cfg.HIT_REVIEWS) -> float:
    """1 or 0, or NaN while unresolved. A miss in a wider window settles the narrower one."""
    if series in have:
        return float(have[series] >= reviews)
    parent = PLANS[plan][series]
    if parent is not None and reviews >= cfg.HIT_REVIEWS and hit(have, parent, plan, reviews) == 0:
        return 0.0
    return np.nan


def read_counts(con) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = {}
    for appid, series, n in con.execute("SELECT appid, series, positive + negative FROM review_counts"):
        out.setdefault(appid, {})[series] = n
    return out


def outcomes(con, games: pd.DataFrame, plan: str) -> pd.DataFrame:
    """One row per game: the counts that were fetched and a hit label per series."""
    counts = read_counts(con)
    have = [counts.get(a, {}) for a in games["appid"]]
    out = games.reset_index(drop=True).copy()
    for series in PLANS[plan]:
        out[f"n_{series}"] = [h.get(series, np.nan) for h in have]
        out[f"hit_{series}"] = [hit(h, series, plan) for h in have]
    return out


# ---------------------------------------------------------------- download

class PacedClient(Client):
    """Falls back to the proven pace for good after any rate limit or server error."""

    def _get_once(self, url: str, params: dict):
        try:
            return super()._get_once(url, params)
        except Retryable as exc:
            if exc.http_status:
                self.interval = cfg.REQUEST_INTERVAL_S
            raise


def download(con, games: pd.DataFrame, plan: str, client, quiet: bool = False) -> None:
    """Settle every game in a fixed random order, so a partial run favours no month or genre."""
    counts, failed, empty = read_counts(con), 0, 0
    rows = sorted(zip(games["appid"], games["release_date"]), key=lambda r: order_key(r[0]))
    todo = [r for r in rows if next_series(counts.get(r[0], {}), plan)]
    with tqdm(todo, unit="game", dynamic_ncols=True, disable=quiet) as bar:
        for appid, release_date in bar:
            have = counts.setdefault(appid, {})
            while series := next_series(have, plan):
                job = make_job(series, appid, release_date)
                url, params, _ = request_for(job, per_page=1)
                try:
                    data, status, attempts = client.get(url, params, parse_reviews, bar.write)
                except JobFailed as exc:
                    save(con, job, "failed", exc.http_status, exc.attempts, str(exc))
                    failed += 1
                    if failed >= MAX_FAILED_IN_A_ROW:
                        raise StopRun(f"{failed} requests failed in a row; check your connection") from exc
                    break
                failed = 0
                save(con, job, "ok" if data else "no_data", status, attempts, data=data)
                if not data:  # an empty answer is unresolved, never a zero
                    empty += 1
                    if empty >= MAX_NO_DATA_IN_A_ROW:
                        raise StopRun(f"{empty} empty answers in a row; Steam may be limiting this connection")
                    break
                empty = 0
                have[series] = data["positive"] + data["negative"]


def unresolved(con, games: pd.DataFrame, plan: str) -> int:
    counts = read_counts(con)
    return sum(next_series(counts.get(a, {}), plan) is not None for a in games["appid"])


# ---------------------------------------------------------------- pilot

def parse_timestamps(response) -> list[tuple[int, int]]:
    reviews = read_json(response)["response"]["reviews"]
    return [(int(r["timestamp_created"]), int(r["timestamp_updated"])) for r in reviews]


def pilot(con, client, sample: pd.DataFrame) -> list[dict]:
    """Test the assumptions behind the windows on 2024 and earlier games."""
    rows = []

    def check(name, ok, value, note):
        rows.append({"check": name, "ok": bool(ok), "value": value, "note": note})
        print(f"[{'pass' if ok else 'FAIL'}] {name}: {value}  {note}")

    def count(appid, start, stop):
        job = Job("pilot", "reviews", int(appid), "pilot", unix(start), unix(stop) - 1,
                  purchase_type=cfg.PURCHASE_ALL)
        url, params, _ = request_for(job, per_page=1)
        data = client.get(url, params, parse_reviews, print)[0]
        return None if data is None else data["positive"] + data["negative"]

    # Do windows use the creation date? A week well after launch, so that filtering by edit date
    # would pull in older reviews; reviews edited after the week show the test could have failed.
    start = datetime.fromisoformat(cfg.CYBERPUNK_DAILY_START) + timedelta(days=PILOT_WEEK_AFTER_LAUNCH)
    job = Job("pilot", "reviews", cfg.CYBERPUNK_APPID, "pilot", unix(start), unix(start + timedelta(days=7)) - 1,
              purchase_type=cfg.PURCHASE_ALL)
    url, params, _ = request_for(job)
    try:
        stamps = client.get(url, params, parse_timestamps, print)[0]
    except (KeyError, TypeError) as exc:
        stamps = []
        print(f"unexpected review fields: {exc!r}")
    inside = sum(job.start <= created <= job.end for created, _ in stamps)
    edited = sum(updated > job.end for _, updated in stamps)
    check("created_inside_window", stamps and inside == len(stamps), inside, f"of {len(stamps)} reviews")
    check("some_edited_after_window", edited > 0, edited, "0 would make the check above inconclusive")

    busy = sample[(sample["release_year"] < 2024) & (sample["stratum"] == "200+")].head(5)
    gaps, repeats = [], []
    for game in busy.itertuples():
        first, stop = window(FIRST_LONG, game.release_date)
        middle = window(FIRST_SHORT, game.release_date)[1]
        whole = count(game.appid, first, stop)
        parts = count(game.appid, first, middle), count(game.appid, middle, stop)
        again = count(game.appid, first, stop)
        known = None not in (whole, again, *parts)
        gaps.append(abs(sum(parts) - whole) if known else np.inf)
        repeats.append(abs(again - whole) if known else np.inf)
    check("split_windows_add_up", max(gaps) == 0, float(max(gaps)), f"largest gap over {len(busy)} games")
    check("repeated_request_agrees", max(repeats) == 0, float(max(repeats)), "largest gap")

    silent = sample[(sample["release_year"] == 2024) & (sample["stratum"] == "0")].head(20)
    empty = sum(count(g.appid, *window(TOTAL, g.release_date)) is None for g in silent.itertuples())
    check("unreviewed_games_return_a_number", empty == 0, empty, f"empty answers from {len(silent)} games")

    quick = PacedClient(cfg.FAST_REQUEST_INTERVAL_S) if isinstance(client, PacedClient) else client
    trial = sample[sample["release_year"] < 2024].head(cfg.PILOT_REQUESTS)  # results are kept
    download(con, trial, GROUPS["2015-2023"], quick)
    steady = quick.interval == cfg.FAST_REQUEST_INTERVAL_S
    rows.append({"check": "fast_pace", "ok": steady, "value": quick.interval,
                 "note": f"seconds between requests after {len(trial)} games; needed for --fast only"})
    print(f"[info] fast_pace: {'allowed' if steady else 'not allowed'}")
    return rows


def pilot_result(path=cfg.OUTCOMES_PILOT_PATH) -> tuple[bool, bool]:
    """(windows behave as assumed, fast pace allowed)."""
    if not path.exists():
        return False, False
    checks = {r["check"]: r["ok"] for r in json.loads(path.read_text(encoding="utf-8"))["checks"]}
    fast = checks.pop("fast_pace")
    return all(checks.values()), fast


# ---------------------------------------------------------------- command line

def blind_games() -> pd.DataFrame:
    """The 2025 games, taken from the locked predictions."""
    return pd.read_csv(cfg.BLIND_PREDICTIONS_PATH, usecols=["appid", "release_date"])


def too_early(now: datetime) -> bool:
    return now < datetime.fromisoformat(cfg.BLIND_DOWNLOAD_FROM).replace(tzinfo=timezone.utc)


def group_games(group: str) -> pd.DataFrame:
    if group == "2025":
        return blind_games()
    sample, _ = load_sample()
    return sample[(sample["release_year"] == 2024) == (group == "2024")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--pilot", action="store_true", help="test the window assumptions, before 2025")
    action.add_argument("--group", choices=GROUPS)
    action.add_argument("--status", action="store_true", help="show progress and exit")
    parser.add_argument("--fast", action="store_true", help="0.5 s between requests, after a clean pilot")
    args = parser.parse_args()

    if args.status:
        if not cfg.OUTCOMES_DB_PATH.exists():
            raise SystemExit("nothing fetched yet")
        con = sqlite3.connect(f"{cfg.OUTCOMES_DB_PATH.as_uri()}?mode=ro", uri=True)
        try:
            for group, plan in GROUPS.items():
                if group == "2025" and not cfg.BLIND_PREDICTIONS_PATH.exists():
                    continue
                games = group_games(group)
                left = unresolved(con, games, plan)
                print(f"{group}: {len(games) - left:,} of {len(games):,} games settled")
        finally:
            con.close()
        return

    require_committed(RULE_FILES)
    windows_ok, fast_ok = pilot_result()
    if args.group and not windows_ok:
        raise SystemExit("the pilot has not passed: run --pilot first and resolve any failed check")
    if args.fast and not fast_ok:
        raise SystemExit("--fast needs a pilot without rate limits or server errors")
    if args.group == "2025":
        require_blind_record()
        if too_early(datetime.now(timezone.utc)):
            raise SystemExit(f"2025 games complete their 365 days first: start from {cfg.BLIND_DOWNLOAD_FROM}")

    con = sqlite3.connect(cfg.OUTCOMES_DB_PATH, timeout=30)
    try:
        con.executescript(SCHEMA)
        if args.pilot:
            checks = pilot(con, PacedClient(), load_sample()[0])
            cfg.OUTCOMES_PILOT_PATH.write_text(json.dumps(
                {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks},
                indent=2), encoding="utf-8")
            if not pilot_result()[0]:
                raise SystemExit("[STOPPED] a window assumption failed; amend the rules before any prediction")
            print("[OK] pilot passed")
            return
        games, plan = group_games(args.group), GROUPS[args.group]
        client = PacedClient(cfg.FAST_REQUEST_INTERVAL_S if args.fast else cfg.REQUEST_INTERVAL_S)
        stopped = None
        try:
            download(con, games, plan, client)
        except KeyboardInterrupt:
            stopped = "interrupted"
        except StopRun as exc:
            stopped = str(exc)
        left = unresolved(con, games, plan)
        print(f"{len(games) - left:,} of {len(games):,} games settled")
        if stopped or left:
            raise SystemExit(f"[STOPPED] {stopped or 'some games are unresolved'}. Progress is saved: "
                             "run the same command again to continue.")
        print("[OK] fetch complete")
    finally:
        con.close()


if __name__ == "__main__":
    main()

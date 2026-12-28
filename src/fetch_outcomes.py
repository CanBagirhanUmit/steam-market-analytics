"""Fetch equal-time review counts into outcomes_api.db, game by game.

Usage (from the project root, in this order):
    .venv/Scripts/python.exe -m src.fetch_outcomes --pilot            # before the predictions
    .venv/Scripts/python.exe -m src.fetch_outcomes --group 2015-2023
    .venv/Scripts/python.exe -m src.fetch_outcomes --group 2024
    .venv/Scripts/python.exe -m src.fetch_outcomes --group 2025       # from 2 January 2027
    .venv/Scripts/python.exe -m src.fetch_outcomes --status           # progress only, no requests

Add --fast for 0.5 s between requests; it needs a clean pilot, and the first rate limit or server
error returns to 0.8 s. After an interruption, run the same command again.

Games without an answer are asked again in a second pass. Those that stay empty become "unavailable"
only if a run at least 20 hours later finds them empty again and without a store page, so expect to
run each group once more on the next day.

Shorter windows are requested only for games that reach 500 reviews in the longer one. A window
inside another cannot hold more reviews, so skipping the rest changes no hit label. Progress
counts games, never requests or outcomes, because the number of requests would reveal the hits.
"""

import argparse
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from itertools import groupby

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
OUTCOMES_SCHEMA = SCHEMA + """
CREATE TABLE IF NOT EXISTS empty_answers (
    appid INTEGER NOT NULL,
    pass INTEGER NOT NULL,            -- one number per pass through the games
    asked_at TEXT NOT NULL,
    in_store INTEGER,                 -- 1 = has a store page, 0 = has none, NULL = not asked
    PRIMARY KEY (appid, pass)
) WITHOUT ROWID;
"""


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
    """One row per game: the counts that were fetched, a hit label per series, and `unavailable`."""
    counts, gone = read_counts(con), unavailable(con)
    have = [counts.get(a, {}) for a in games["appid"]]
    out = games.reset_index(drop=True).copy()
    for series in PLANS[plan]:
        out[f"n_{series}"] = [h.get(series, np.nan) for h in have]
        out[f"hit_{series}"] = [hit(h, series, plan) for h in have]
    return out.assign(unavailable=out["appid"].isin(gone))


# ---------------------------------------------------------------- unavailable games

def now() -> datetime:
    return datetime.now(timezone.utc)


def unavailable(con, min_hours: float = cfg.UNAVAILABLE_MIN_HOURS) -> set[int]:
    """Games that Steam no longer answers for. Not a zero, not a flop, and not a failed request.

    All three must hold: no count was ever returned; the review service gave an empty answer in at
    least two separate passes, the first and the last at least `min_hours` apart; and in the last of
    them the store had no page for the game. The store does not say whether a game was removed or is
    only hidden in this region.
    """
    if not con.execute("SELECT 1 FROM sqlite_master WHERE name = 'empty_answers'").fetchone():
        return set()  # a database from before this rule
    rows = con.execute("SELECT appid, pass, asked_at, in_store FROM empty_answers WHERE appid NOT IN "
                       "(SELECT appid FROM review_counts) ORDER BY appid, pass").fetchall()
    out = set()
    for appid, group in groupby(rows, key=lambda r: r[0]):
        seen = list(group)
        first, last = (datetime.fromisoformat(r[2]) for r in (seen[0], seen[-1]))
        if (len(seen) >= cfg.UNAVAILABLE_MIN_PASSES and last - first >= timedelta(hours=min_hours)
                and seen[-1][3] == 0):
            out.add(appid)
    return out


def parse_store(response) -> bool:
    """Whether the store has a page for the game. Anything but a clear yes or no is retried."""
    body = read_json(response)  # a rate-limited store may answer "null", which is retried here
    if response.status_code != 200:
        raise JobFailed(f"HTTP {response.status_code}", response.status_code, 1)
    try:
        (entry,) = body.values()
        return {True: True, False: False}[entry["success"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise Retryable("unexpected store answer", 200) from exc


def in_store(store, appid: int, notify) -> bool:
    return store.get(cfg.STORE_URL, {"appids": int(appid), "filters": "basic"}, parse_store, notify)[0]


def require_control(client, store, notify) -> None:
    """Stop unless both services answer for a game that certainly has reviews and a store page.

    Without this, an outage or a block would look like a list of unavailable games.
    """
    job = make_job(TOTAL, cfg.CYBERPUNK_APPID, cfg.CYBERPUNK_DAILY_START)
    url, params, _ = request_for(job, per_page=1)
    try:
        data = client.get(url, params, parse_reviews, notify)[0]
        ok = bool(data) and data["positive"] + data["negative"] > 0 and in_store(store, job.appid, notify)
    except JobFailed as exc:
        raise StopRun(f"the control game failed ({exc}); check your connection") from exc
    if not ok:
        raise StopRun("the control game got an empty answer; Steam may be limiting this connection")


def next_pass(con) -> int:
    return con.execute("SELECT COALESCE(MAX(pass), 0) + 1 FROM empty_answers").fetchone()[0]


def record_empty(con, number: int, rows: list[tuple]) -> None:
    """Store empty answers of one pass: (appid, asked_at, in_store or None if not asked)."""
    with con:
        con.executemany("INSERT INTO empty_answers VALUES (?, ?, ?, ?)",
                        [(appid, number, asked_at, found) for appid, asked_at, found in rows])


# ---------------------------------------------------------------- download

class PacedClient(Client):
    """Counts its requests, and falls back to the proven pace for good after any rate limit or server error."""

    def __init__(self, interval: float = cfg.REQUEST_INTERVAL_S):
        super().__init__(interval)
        self.sent = 0

    def _get_once(self, url: str, params: dict):
        self.sent += 1
        try:
            return super()._get_once(url, params)
        except Retryable as exc:
            if exc.http_status:
                self.interval = cfg.REQUEST_INTERVAL_S
            raise


def unsettled(con, games: pd.DataFrame, plan: str) -> list[tuple[int, str]]:
    """Games that still need a request, in a fixed random order, so a partial run favours no month or genre."""
    counts, gone = read_counts(con), unavailable(con)
    rows = sorted(zip(games["appid"], games["release_date"]), key=lambda r: order_key(r[0]))
    return [r for r in rows if r[0] not in gone and next_series(counts.get(r[0], {}), plan)]


def unresolved(con, games: pd.DataFrame, plan: str) -> int:
    """Games without a settled answer. Unavailable games are settled, and counted apart."""
    return len(unsettled(con, games, plan))


def ask(con, client, appid: int, release_date: str, have: dict, plan: str, notify) -> str:
    """Request what a game still needs. Returns "ok", "empty" or "failed"."""
    while series := next_series(have, plan):
        job = make_job(series, appid, release_date)
        url, params, _ = request_for(job, per_page=1)
        try:
            data, status, attempts = client.get(url, params, parse_reviews, notify)
        except JobFailed as exc:
            save(con, job, "failed", exc.http_status, exc.attempts, str(exc))
            return "failed"
        save(con, job, "ok" if data else "no_data", status, attempts, data=data)
        if not data:  # never a zero
            return "empty"
        have[series] = data["positive"] + data["negative"]
    return "ok"


def download(con, games: pd.DataFrame, plan: str, client, store, quiet: bool = False) -> None:
    """Settle every game: first those never asked, then the ones that gave no answer.

    Games without an answer wait for the second pass, in this run and in every later one. They can
    therefore not trip the first pass's breaker again and hide the games behind them.
    """
    con.executescript(OUTCOMES_SCHEMA)
    tried = {r[0] for r in con.execute("SELECT DISTINCT appid FROM fetch_log WHERE status != 'ok'")}
    empty = first_pass(con, [r for r in unsettled(con, games, plan) if r[0] not in tried], plan, client, quiet)
    waiting = unsettled(con, games, plan)
    if waiting:
        second_pass(con, waiting, empty, plan, client, store, quiet)


def first_pass(con, rows: list, plan: str, client, quiet: bool) -> list[tuple]:
    """Ask games for the first time. Returns the empty answers, which the control must still confirm.

    Here a streak without data means trouble: these games are in random order and new to this database.
    """
    counts, failed, streak, empty = read_counts(con), 0, 0, []
    with tqdm(rows, unit="game", dynamic_ncols=True, disable=quiet) as bar:
        for appid, release_date in bar:
            result = ask(con, client, appid, release_date, counts.setdefault(appid, {}), plan, bar.write)
            failed = failed + 1 if result == "failed" else 0
            streak = {"ok": 0, "empty": streak + 1, "failed": streak}[result]
            if result == "empty" and not counts[appid]:
                empty.append((appid, now().isoformat(timespec="seconds"), None))
            if failed >= MAX_FAILED_IN_A_ROW:
                raise StopRun(f"{failed} requests failed in a row; check your connection")
            if streak >= MAX_NO_DATA_IN_A_ROW:
                raise StopRun(f"{streak} empty answers in a row; Steam may be limiting this connection")
    return empty


def second_pass(con, rows: list, empty: list[tuple], plan: str, client, store, quiet: bool) -> None:
    """Ask again the games that gave no answer, and look for them in the store.

    Streaks are expected here, so a control game decides whether Steam is still answering. An empty
    answer is recorded only after the control has succeeded.
    """
    require_control(client, store, print)
    record_empty(con, next_pass(con), empty)
    counts, number, failed, pending = read_counts(con), next_pass(con), 0, []
    with tqdm(rows, unit="game", desc="second pass", dynamic_ncols=True, disable=quiet) as bar:
        for appid, release_date in bar:
            result = ask(con, client, appid, release_date, counts.setdefault(appid, {}), plan, bar.write)
            if result == "empty" and not counts[appid]:
                asked_at = now().isoformat(timespec="seconds")
                try:
                    found = in_store(store, appid, bar.write)
                except JobFailed:
                    result, found = "failed", None
                pending.append((appid, asked_at, found))
            failed += result == "failed"
            if failed >= MAX_FAILED_IN_A_ROW or len(pending) >= MAX_NO_DATA_IN_A_ROW:
                require_control(client, store, bar.write)
                record_empty(con, number, pending)
                failed, pending = 0, []
        if pending:
            require_control(client, store, bar.write)
            record_empty(con, number, pending)


# ---------------------------------------------------------------- pilot

def parse_timestamps(response) -> list[tuple[int, int]]:
    reviews = read_json(response)["response"]["reviews"]
    return [(int(r["timestamp_created"]), int(r["timestamp_updated"])) for r in reviews]


def pilot(client, store, sample: pd.DataFrame) -> list[dict]:
    """Test the assumptions behind the windows on 2024 and earlier games.

    Every answer comes from Steam during this run: nothing is read from or written to outcomes_api.db.
    """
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

    # Two passes seconds apart, with the store and the control game, by the code of the real download.
    silent = sample[(sample["release_year"] == 2024) & (sample["stratum"] == "0")].head(20)
    con = memory_db()
    download(con, silent, GROUPS["2024"], client, store)
    zeros = sum(counts[TOTAL] == 0 for counts in read_counts(con).values())
    gone = unavailable(con, min_hours=0)
    left = [int(a) for a, _ in unsettled(con, silent, GROUPS["2024"]) if a not in gone]
    check("unreviewed_games_return_zero", zeros > 0, zeros, f"true zeros from {len(silent)} games")
    check("empty_answers_are_unavailable_games", not left, len(left),
          f"unexplained empty answers; {len(gone)} of {len(silent)} games unavailable: {sorted(gone)}")

    # An empty database, so that games stored by an earlier run cannot stand in for live requests.
    quick = PacedClient(cfg.FAST_REQUEST_INTERVAL_S) if isinstance(client, PacedClient) else client
    trial = sample[sample["release_year"] < 2024].head(cfg.PILOT_REQUESTS)
    before, began = quick.sent, time.monotonic()
    download(memory_db(), trial, GROUPS["2015-2023"], quick, store)
    sent, seconds = quick.sent - before, time.monotonic() - began
    steady = quick.interval == cfg.FAST_REQUEST_INTERVAL_S and sent >= len(trial) > 0
    rows.append({"check": "fast_pace", "ok": steady, "value": quick.interval,
                 "note": f"minimum gap in seconds after {sent} live requests for {len(trial)} games in "
                         f"{seconds:.0f} s; needed for --fast only"})
    print(f"[info] fast_pace: {'allowed' if steady else 'not allowed'} after {sent} live requests")
    return rows


def memory_db():
    con = sqlite3.connect(":memory:")
    con.executescript(OUTCOMES_SCHEMA)
    return con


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


def progress(con, games: pd.DataFrame, plan: str) -> str:
    left, gone = unresolved(con, games, plan), len(unavailable(con) & set(games["appid"]))
    return f"{len(games) - left:,} of {len(games):,} games settled, {gone:,} of them unavailable"


def run_pilot() -> None:
    try:
        checks = pilot(PacedClient(), Client(cfg.STORE_REQUEST_INTERVAL_S), load_sample()[0])
    except (StopRun, JobFailed) as exc:
        raise SystemExit(f"[STOPPED] the pilot did not finish and recorded nothing: {exc}")
    cfg.OUTCOMES_PILOT_PATH.write_text(json.dumps(
        {"run_at": now().isoformat(timespec="seconds"), "checks": checks}, indent=2) + "\n", encoding="utf-8")
    if not pilot_result()[0]:
        raise SystemExit("[STOPPED] a window assumption failed; amend the rules before any prediction")
    print("[OK] pilot passed")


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
                print(f"{group}: {progress(con, games, plan)}")
        finally:
            con.close()
        return

    require_committed(RULE_FILES)
    if args.pilot:
        run_pilot()
        return
    windows_ok, fast_ok = pilot_result()
    if not windows_ok:
        raise SystemExit("the pilot has not passed: run --pilot first and resolve any failed check")
    if args.fast and not fast_ok:
        raise SystemExit("--fast needs a pilot without rate limits or server errors")
    if args.group == "2025":
        require_blind_record()
        if too_early(now()):
            raise SystemExit(f"2025 games complete their 365 days first: start from {cfg.BLIND_DOWNLOAD_FROM}")

    con = sqlite3.connect(cfg.OUTCOMES_DB_PATH, timeout=30)
    try:
        con.executescript(OUTCOMES_SCHEMA)
        games, plan = group_games(args.group), GROUPS[args.group]
        client = PacedClient(cfg.FAST_REQUEST_INTERVAL_S if args.fast else cfg.REQUEST_INTERVAL_S)
        stopped = None
        try:
            download(con, games, plan, client, Client(cfg.STORE_REQUEST_INTERVAL_S))
        except KeyboardInterrupt:
            stopped = "interrupted"
        except StopRun as exc:
            stopped = str(exc)
        print(progress(con, games, plan))
        if stopped or unresolved(con, games, plan):
            raise SystemExit(f"[STOPPED] {stopped or 'some games are unresolved'}. Progress is saved: run the same "
                             f"command again. Empty answers need a run at least {cfg.UNAVAILABLE_MIN_HOURS} hours "
                             "after the first.")
        print("[OK] fetch complete")
    finally:
        con.close()


if __name__ == "__main__":
    main()

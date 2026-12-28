"""Fetch achievement percentages and review counts for the cohort into steam_api.db.

Usage (from the project root, after src.select_cohort):
    .venv/Scripts/python.exe -m src.fetch_steam_api --smoke    # 20 games, about 1 minute
    .venv/Scripts/python.exe -m src.fetch_steam_api            # everything, 20-25 minutes
    .venv/Scripts/python.exe -m src.fetch_steam_api --status   # progress only, no requests

Each result is committed as it arrives. After Ctrl+C, a crash or a network failure, run the
same command again: finished requests are skipped and failed ones are retried.
No review text and no Steam IDs are stored.
"""

import argparse
import json
import random
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from tqdm import tqdm

from src import config as cfg

TIMEOUT_S = (10, 30)
MAX_ATTEMPTS = 6
MAX_BACKOFF_S = 60
MAX_FAILED_IN_A_ROW = 3    # the connection or the API is down: stop and resume later
MAX_NO_DATA_IN_A_ROW = 8   # this many "missing" games in a row looks like a block
EARLY_MINUTES = cfg.EARLY_PLAYTIME_HOURS * 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS fetch_log (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    appid INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'no_data', 'failed')),
    http_status INTEGER, attempts INTEGER NOT NULL, error TEXT, fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS achievements (
    appid INTEGER NOT NULL, api_name TEXT NOT NULL, percent REAL NOT NULL,
    PRIMARY KEY (appid, api_name)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS review_counts (
    job_id TEXT PRIMARY KEY,
    appid INTEGER NOT NULL,
    series TEXT NOT NULL,             -- also the purchase scope; see build_jobs functions
    window_start INTEGER NOT NULL,    -- Unix seconds, both ends inclusive
    window_end INTEGER NOT NULL,
    playtime_max_hours INTEGER,       -- NULL = any playtime
    positive INTEGER NOT NULL, negative INTEGER NOT NULL,
    -- Newest reviews in the window, up to 100; only for sanity-checking the proxy.
    sample_neg_early INTEGER, sample_neg_early_refunded INTEGER,
    sample_neg_later INTEGER, sample_neg_later_refunded INTEGER
);
"""


class Retryable(Exception):
    """A temporary problem; carries an optional server-requested wait."""

    def __init__(self, message: str, http_status: int | None = None, wait: float | None = None):
        super().__init__(message)
        self.http_status, self.wait = http_status, wait


class JobFailed(Exception):
    def __init__(self, message: str, http_status: int | None, attempts: int):
        super().__init__(message)
        self.http_status, self.attempts = http_status, attempts


class StopRun(Exception):
    """Something no retry will fix during this run."""


@dataclass(frozen=True)
class Job:
    job_id: str
    kind: str
    appid: int
    series: str = ""
    start: int = 0
    end: int = 0
    max_hours: int | None = None
    purchase_type: int = cfg.PURCHASE_STEAM  # the only refundable copies
    language: str = "all"


# ---------------------------------------------------------------- job list

def unix(day: datetime) -> int:
    return int(day.replace(tzinfo=timezone.utc).timestamp())


def review_jobs(appid: int, series: str, start: datetime, stop: datetime) -> list[Job]:
    """Two requests per window [start, stop): any playtime, then at most 2 hours."""
    return [Job(f"{series}:{appid}:{start:%Y-%m-%d}:{'lt2h' if hours else 'all'}", "reviews",
                appid, series, unix(start), unix(stop) - 1, hours)
            for hours in (None, cfg.EARLY_PLAYTIME_HOURS)]


def build_jobs(cohort: pd.DataFrame, smoke: bool) -> list[Job]:
    if smoke:
        cohort = cohort[cohort["in_smoke"] == 1]
    jobs = [Job(f"achievements:{cfg.CYBERPUNK_APPID}", "achievements", cfg.CYBERPUNK_APPID)]
    jobs += [Job(f"achievements:{a}", "achievements", int(a)) for a in cohort["appid"]
             if a != cfg.CYBERPUNK_APPID]
    for row in cohort[cohort["in_review_subset"] == 1].itertuples():
        start = datetime.fromisoformat(row.release_date)
        jobs += review_jobs(row.appid, "first_year", start,
                            start + timedelta(days=cfg.FIRST_YEAR_DAYS))
    months = [m.to_pydatetime() for m in
              pd.date_range(cfg.CYBERPUNK_FIRST_MONTH, cfg.CYBERPUNK_LAST_MONTH, freq="MS")]
    days = [d.to_pydatetime() for d in
            pd.date_range(cfg.CYBERPUNK_DAILY_START, periods=cfg.CYBERPUNK_DAILY_DAYS)]
    if smoke:
        months, days = months[:3], days[:3]
    for month in months:
        jobs += review_jobs(cfg.CYBERPUNK_APPID, "cp_monthly", month,
                            (pd.Timestamp(month) + pd.offsets.MonthBegin(1)).to_pydatetime())
    for day in days:
        jobs += review_jobs(cfg.CYBERPUNK_APPID, "cp_daily", day, day + timedelta(days=1))
    assert len({j.job_id for j in jobs}) == len(jobs), "duplicate job ids"
    return jobs


# ---------------------------------------------------------------- HTTP

class Client:
    def __init__(self, interval: float = cfg.REQUEST_INTERVAL_S):
        self.session = requests.Session()
        self.interval = interval
        self.next_start = 0.0

    def _get_once(self, url: str, params: dict) -> requests.Response:
        time.sleep(max(0.0, self.next_start - time.monotonic()))
        self.next_start = time.monotonic() + self.interval
        try:
            response = self.session.get(url, params=params, timeout=TIMEOUT_S,
                                        allow_redirects=False)
        except requests.RequestException as exc:  # drops, resets, timeouts, cut-off bodies
            self.session.close()                  # do not reuse a broken connection
            raise Retryable(type(exc).__name__) from exc
        code = response.status_code
        if 300 <= code < 400:
            raise StopRun(f"{url} now redirects to {response.headers.get('Location')}; "
                          "the endpoint has probably moved")
        if code == 429 or code >= 500:
            wait = response.headers.get("Retry-After", "")
            raise Retryable(f"HTTP {code}", code, float(wait) if wait.isdigit() else None)
        return response

    def get(self, url: str, params: dict, parse, notify):
        """Return (parsed value, HTTP status, attempts); parse may raise Retryable."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._get_once(url, params)
                return parse(response), response.status_code, attempt
            except Retryable as exc:
                if attempt == MAX_ATTEMPTS:
                    raise JobFailed(str(exc), exc.http_status, attempt) from exc
                backoff = min(MAX_BACKOFF_S, 2 ** attempt) * random.uniform(0.75, 1.25)
                # Obey the server's wait, but never sleep for more than 5 minutes.
                wait = min(max(backoff, exc.wait or 0), 300)
                notify(f"{exc}: retry {attempt}/{MAX_ATTEMPTS - 1} in {wait:.0f}s")
                time.sleep(wait)


def read_json(response: requests.Response) -> dict:
    try:
        body = response.json()
    except ValueError as exc:
        raise Retryable("response is not JSON", response.status_code) from exc
    if not isinstance(body, dict):
        raise Retryable("unexpected JSON shape", response.status_code)
    return body


def parse_achievements(response) -> list[tuple[str, float]] | None:
    """None means Steam has no achievement data for the game (HTTP 403 with body {})."""
    body = read_json(response)
    if response.status_code not in (200, 403) or (response.status_code == 403 and body):
        raise JobFailed(f"HTTP {response.status_code}", response.status_code, 1)
    items = body.get("achievementpercentages", {}).get("achievements", [])
    return [(str(i["name"]), float(i["percent"])) for i in items] or None


def parse_reviews(response) -> dict | None:
    """None means the game is unknown to the review service (empty response object)."""
    body = read_json(response)
    if response.status_code != 200:
        raise JobFailed(f"HTTP {response.status_code}", response.status_code, 1)
    if body.get("response") == {}:
        return None
    try:
        payload = body["response"]
        summary = payload["query_summary"]
        result = {"positive": int(summary["total_positive"]),
                  "negative": int(summary["total_negative"]),
                  "sample_neg_early": 0, "sample_neg_early_refunded": 0,
                  "sample_neg_later": 0, "sample_neg_later_refunded": 0}
        if result["positive"] + result["negative"] != int(payload["total_matching"]):
            raise Retryable("review totals disagree", 200)
        for review in payload.get("reviews", []):
            minutes = review.get("author", {}).get("playtime_at_review")
            if review.get("voted_up") or minutes is None:
                continue
            group = "sample_neg_early" if minutes <= EARLY_MINUTES else "sample_neg_later"
            result[group] += 1
            result[f"{group}_refunded"] += bool(review.get("refunded"))
        return result
    except (KeyError, TypeError) as exc:
        raise Retryable(f"missing field {exc}", 200) from exc


# ---------------------------------------------------------------- storage

def save(con, job: Job, status: str, http_status, attempts: int, error=None, data=None) -> None:
    """Write one result and its log row in a single transaction."""
    with con:
        if status == "ok" and job.kind == "achievements":
            con.execute("DELETE FROM achievements WHERE appid = ?", (job.appid,))
            con.executemany("INSERT INTO achievements VALUES (?, ?, ?)",
                            [(job.appid, name, pct) for name, pct in data])
        elif status == "ok":
            con.execute(
                "INSERT OR REPLACE INTO review_counts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (job.job_id, job.appid, job.series, job.start, job.end, job.max_hours,
                 data["positive"], data["negative"],
                 data["sample_neg_early"], data["sample_neg_early_refunded"],
                 data["sample_neg_later"], data["sample_neg_later_refunded"]))
        con.execute("INSERT OR REPLACE INTO fetch_log VALUES (?,?,?,?,?,?,?,?)",
                    (job.job_id, job.kind, job.appid, status, http_status, attempts, error,
                     datetime.now(timezone.utc).isoformat(timespec="seconds")))


def pending_jobs(con, jobs: list[Job]) -> list[Job]:
    done = {r[0] for r in con.execute("SELECT job_id FROM fetch_log WHERE status != 'failed'")}
    return [j for j in jobs if j.job_id not in done]


def request_for(job: Job, per_page: int = 100):
    if job.kind == "achievements":
        return cfg.ACHIEVEMENTS_URL, {"gameid": job.appid}, parse_achievements
    query = {
        "appid": job.appid, "languages": [job.language], "filter": 1,  # 1 = most recent first
        "purchase_type": job.purchase_type,
        "filter_offtopic_activity": False,  # keep "review bomb" periods
        "num_per_page": per_page, "date_range_start": job.start, "date_range_end": job.end,
    }
    if job.max_hours is not None:
        query["playtime_max_hours"] = job.max_hours
    return cfg.REVIEWS_URL, {"input_json": json.dumps(query)}, parse_reviews


def run(con, todo: list[Job], client: Client) -> None:
    failed_in_a_row, no_data_streak = 0, []
    with tqdm(todo, unit="req", dynamic_ncols=True, mininterval=0.5) as bar:
        for job in bar:
            bar.set_description(job.kind)
            url, params, parse = request_for(job)
            try:
                data, http_status, attempts = client.get(url, params, parse, bar.write)
            except JobFailed as exc:
                save(con, job, "failed", exc.http_status, exc.attempts, str(exc))
                bar.write(f"failed {job.job_id}: {exc}")
                failed_in_a_row += 1
                if failed_in_a_row >= MAX_FAILED_IN_A_ROW:
                    raise StopRun(f"{failed_in_a_row} requests failed in a row; "
                                  "check your connection") from exc
                continue
            failed_in_a_row = 0
            save(con, job, "ok" if data else "no_data", http_status, attempts, data=data)
            no_data_streak = [] if data else no_data_streak + [job.job_id]
            if len(no_data_streak) >= MAX_NO_DATA_IN_A_ROW:
                with con:  # do not trust these answers: retry them next time
                    con.executemany("UPDATE fetch_log SET status = 'failed', "
                                    "error = 'suspicious no_data streak' WHERE job_id = ?",
                                    [(j,) for j in no_data_streak])
                raise StopRun(f"{len(no_data_streak)} empty answers in a row; "
                              "Steam may be limiting this connection")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help=f"only {cfg.SMOKE_GAMES} games")
    parser.add_argument("--status", action="store_true", help="show progress and exit")
    args = parser.parse_args(argv)
    if not cfg.API_DB_PATH.exists():
        raise SystemExit("steam_api.db not found; run src.select_cohort first")

    con = sqlite3.connect(cfg.API_DB_PATH, timeout=30)
    try:
        con.executescript(SCHEMA)
        jobs = build_jobs(pd.read_sql("SELECT * FROM cohort", con), args.smoke)
        todo = pending_jobs(con, jobs)
        print(f"{len(jobs) - len(todo):,} of {len(jobs):,} requests already done; "
              f"{len(todo):,} to go (at least {len(todo) * cfg.REQUEST_INTERVAL_S / 60:.0f} min)")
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
        counts = dict(con.execute("SELECT status, COUNT(*) FROM fetch_log GROUP BY status"))
        print(f"stored in steam_api.db: {counts}")
        if stopped or left:
            raise SystemExit(f"[STOPPED] {stopped or 'some requests failed'}; {left:,} requests "
                             "left. Progress is saved: run the same command again to resume.")
        print("[OK] fetch complete")
    finally:
        con.close()


if __name__ == "__main__":
    main()

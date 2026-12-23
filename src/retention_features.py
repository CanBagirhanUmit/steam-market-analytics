"""Turn fetched API data into funnel metrics and the <2h negative-review proxy.

Usage (from the project root, after src.fetch_steam_api):
    .venv/Scripts/python.exe -m src.retention_features [--smoke]

All of these are post-launch measurements: none may be used as a Session 4 model input.
The <2h negative share is a refund-zone friction PROXY, not a refund rate.
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd

from src import config as cfg
from src.build_warehouse import Audit
from src.fetch_steam_api import build_jobs, pending_jobs

PERCENT_FLOOR = 0.05         # Steam rounds to 0.1, so 0.0 means "below 0.05%"
BROKEN_ACTIVATION = 5.0      # almost nobody unlocks anything: achievements are not working
TRIVIAL_MEDIAN = 80.0        # most owners unlock most achievements: no funnel to measure
CURVE_POINTS = 11            # the curve at 0%, 10%, ..., 100% of achievements
CURVE_COLUMNS = [f"curve_{p:03d}" for p in np.linspace(0, 100, CURVE_POINTS).astype(int)]
FUNNEL_COLUMNS = ["activation_pct", "median_rel", "q25_rel", "rarest_pct", "decay_slope"]
MAX_UNRESOLVED_SHARE = 0.01


def output_dirs(smoke: bool):
    """(tables, figures, features file); smoke runs never write into outputs/."""
    if smoke:
        dirs = cfg.SMOKE_DIR, cfg.SMOKE_DIR, cfg.SMOKE_DIR / cfg.FEATURES_PATH.name
    else:
        dirs = cfg.APP_DATA_DIR, cfg.FIGURES_DIR, cfg.FEATURES_PATH
    for folder in dirs[:2]:
        folder.mkdir(parents=True, exist_ok=True)
    return dirs


def write_csv(table: pd.DataFrame, path) -> None:
    table.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"  {path.name:32} {len(table):>5} rows {path.stat().st_size:>8,} bytes")


def print_audit(audit: Audit) -> None:
    for section, metric, value, status, note in audit.rows:
        print(f"[{status:4}] {section + '.' + metric:44} {value:>9,.6g}  {note}")
    if audit.failures:
        raise SystemExit(f"{len(audit.failures)} check(s) failed")


def wilson(successes, total, z: float = 1.959964):
    """95% Wilson interval; NaN where total is 0."""
    total = np.where(np.asarray(total, float) > 0, total, np.nan)
    p = successes / total
    centre = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return centre - half, centre + half


def funnel_metrics(percents: np.ndarray) -> dict:
    """Describe the unlock curve, sorted from most to least common achievement.

    The curve is ordered by rarity, not by the order players meet the achievements.
    """
    p = np.sort(percents)[::-1]
    top = p[0]
    rank = np.linspace(0, 1, len(p))
    out = {
        "n_achievements": len(p),
        "activation_pct": top,
        "median_pct": np.median(p),
        "median_rel": np.median(p) / top if top > 0 else np.nan,
        "q25_rel": np.percentile(p, 25) / top if top > 0 else np.nan,
        # Upper bound on 100% completion: nobody can finish more often than the rarest unlock.
        "rarest_pct": p[-1],
        # Log-percent lost from the most common to the rarest unlock (more negative = steeper).
        "decay_slope": np.polyfit(rank, np.log(np.clip(p, PERCENT_FLOOR, None)), 1)[0],
    }
    curve = np.interp(np.linspace(0, 1, CURVE_POINTS), rank, p)
    return out | dict(zip(CURVE_COLUMNS, curve.round(1)))


def quality_flag(row) -> str:
    """'ok', or the first reason a game cannot enter the funnel analysis."""
    if pd.isna(row["n_achievements"]):
        return "no_api_data"
    if row["n_achievements"] < cfg.COHORT_MIN_ACHIEVEMENTS:
        return "too_few_achievements"
    if row["n_achievements"] > cfg.COHORT_MAX_ACHIEVEMENTS:
        return "achievement_spam"
    if row["activation_pct"] < BROKEN_ACTIVATION:
        return "broken_activation"
    if row["median_pct"] >= TRIVIAL_MEDIAN:
        return "trivial_achievements"
    return "ok"


def early_review_metrics(counts: pd.DataFrame) -> pd.DataFrame:
    """First-year review counts per game, all playtimes next to at most 2 hours."""
    first = counts[counts["series"] == "first_year"]
    total = first[first["playtime_max_hours"].isna()].set_index("appid")
    early = first[first["playtime_max_hours"].notna()].set_index("appid")
    out = pd.DataFrame({
        "neg_reviews_y1": total["negative"], "pos_reviews_y1": total["positive"],
        "neg_lt2h_y1": early["negative"], "pos_lt2h_y1": early["positive"]}).dropna()
    enough = out["neg_reviews_y1"] >= cfg.MIN_NEGATIVE_FOR_PROXY
    low, high = wilson(out["neg_lt2h_y1"], out["neg_reviews_y1"])
    out["neg_lt2h_share"] = (out["neg_lt2h_y1"] / out["neg_reviews_y1"]).where(enough)
    out["neg_lt2h_low"] = pd.Series(low, out.index).where(enough)
    out["neg_lt2h_high"] = pd.Series(high, out.index).where(enough)
    # Short games push both shares up, so the positive-review share is the comparison base.
    positive = out["pos_reviews_y1"].where(out["pos_reviews_y1"] >= cfg.MIN_NEGATIVE_FOR_PROXY)
    out["pos_lt2h_share"] = out["pos_lt2h_y1"] / positive
    return out.astype({c: int for c in
                       ("neg_reviews_y1", "pos_reviews_y1", "neg_lt2h_y1", "pos_lt2h_y1")})


def cyberpunk_timeline(counts: pd.DataFrame) -> pd.DataFrame:
    cp = counts[counts["series"].isin(["cp_monthly", "cp_daily"])]
    keys = ["series", "window_start", "window_end"]
    total = cp[cp["playtime_max_hours"].isna()].set_index(keys)[["positive", "negative"]]
    early = cp[cp["playtime_max_hours"].notna()].set_index(keys)[["positive", "negative"]]
    out = total.join(early.add_suffix("_lt2h"), how="inner").reset_index()
    for col in ("window_start", "window_end"):
        out[col] = pd.to_datetime(out[col], unit="s").dt.strftime("%Y-%m-%d")
    out["granularity"] = out["series"].str.removeprefix("cp_")
    reviews = out["positive"] + out["negative"]
    out["positive_share"] = (out["positive"] / reviews.where(reviews > 0)).round(4)
    low, high = wilson(out["negative_lt2h"], out["negative"])
    out["neg_lt2h_share"] = (out["negative_lt2h"]
                             / out["negative"].where(out["negative"] > 0)).round(4)
    out["neg_lt2h_low"], out["neg_lt2h_high"] = np.round(low, 4), np.round(high, 4)
    return out[["granularity", "window_start", "window_end", "positive", "negative",
                "positive_lt2h", "negative_lt2h", "positive_share",
                "neg_lt2h_share", "neg_lt2h_low", "neg_lt2h_high"]
               ].sort_values(["granularity", "window_start"])


def check_everything(audit, games, counts, timeline, achievements, smoke) -> None:
    audit.check("features", "one_row_per_game", games["appid"].is_unique, len(games))
    bad = (~achievements["percent"].between(0, 100)).sum()
    audit.check("features", "percent_out_of_range", bad == 0, bad)
    ok = games[games["quality_flag"] == "ok"]
    nulls = ok[FUNNEL_COLUMNS].isna().sum().sum()
    audit.check("features", "nulls_in_usable_funnels", nulls == 0, nulls)
    share = len(ok) / len(games)
    audit.check("features", "usable_funnel_share", share >= 0.8, share, "expected at least 0.8")
    pairs = counts.assign(limit=counts["playtime_max_hours"].fillna(-1)).pivot_table(
        index=["appid", "series", "window_start"], columns="limit",
        values=["positive", "negative"])
    wrong = sum((pairs[(c, 2.0)] > pairs[(c, -1.0)]).sum() for c in ("positive", "negative"))
    audit.check("features", "lt2h_count_above_total", wrong == 0, wrong)
    metrics = [c for c in games.columns if c in cfg.SESSION4_FORBIDDEN_FEATURES]
    unlisted = set(FUNNEL_COLUMNS) | {"neg_lt2h_share", "pos_lt2h_share"}
    unlisted -= set(metrics)
    audit.check("leakage", "metrics_missing_from_forbidden_list", not unlisted, len(unlisted))
    if not smoke:
        # Reviews started on 10 December, so the daily rows must add up to the monthly total.
        dec = timeline[timeline["window_start"].str.startswith("2020-12")]
        sums = dec.groupby("granularity")[["positive", "negative"]].sum().sum(axis=1)
        gap = abs(sums["daily"] - sums["monthly"]) / sums["monthly"]
        audit.check("features", "cyberpunk_daily_vs_monthly_gap", gap <= 0.005, gap,
                    "relative difference, December 2020")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    tables_dir, _, features_path = output_dirs(args.smoke)

    con = sqlite3.connect(f"{cfg.API_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        cohort = pd.read_sql("SELECT * FROM cohort", con)
        jobs = build_jobs(cohort, args.smoke)
        left = pending_jobs(con, jobs)
        if len(left) > MAX_UNRESOLVED_SHARE * len(jobs):
            raise SystemExit(f"{len(left):,} of {len(jobs):,} requests are missing; "
                             "run src.fetch_steam_api until it finishes")
        job_ids = {j.job_id for j in jobs}
        achievements = pd.read_sql("SELECT * FROM achievements", con)
        counts = pd.read_sql("SELECT * FROM review_counts", con)
        log = pd.read_sql("SELECT * FROM fetch_log", con)
    finally:
        con.close()
    if args.smoke:
        cohort = cohort[cohort["in_smoke"] == 1]
    counts = counts[counts["job_id"].isin(job_ids)]
    log = log[log["job_id"].isin(job_ids)]

    metrics = {appid: funnel_metrics(group.to_numpy())
               for appid, group in achievements.groupby("appid")["percent"]}
    funnels = pd.DataFrame.from_dict(metrics, orient="index").rename_axis("appid").reset_index()
    games = (cohort.merge(funnels, on="appid", how="left", validate="1:1")
             .merge(early_review_metrics(counts).reset_index(), on="appid", how="left",
                    validate="1:1"))
    games["quality_flag"] = games.apply(quality_flag, axis=1)
    timeline = cyberpunk_timeline(counts)

    audit = Audit()
    for (kind, status), n in log.groupby(["kind", "status"]).size().items():
        audit.info("fetch", f"{kind}_{status}", n)
    audit.info("fetch", "unresolved_requests", len(left), "failed after retries")
    audit.info("fetch", "requests_that_needed_retries", (log["attempts"] > 1).sum())
    for flag, n in games["quality_flag"].value_counts().items():
        audit.info("funnel", flag, n, "usable" if flag == "ok" else "excluded from clustering")
    audit.info("proxy", "games_with_review_data", games["neg_reviews_y1"].notna().sum())
    audit.info("proxy", "games_with_valid_proxy", games["neg_lt2h_share"].notna().sum(),
               f"at least {cfg.MIN_NEGATIVE_FOR_PROXY} negative first-year reviews")
    for group, label in (("early", "at most 2h"), ("later", "over 2h")):
        # Unfiltered requests only: the <2h requests would over-represent early reviews.
        sample = counts[(counts["series"] == "first_year") & counts["playtime_max_hours"].isna()]
        n = sample[f"sample_neg_{group}"].sum()
        audit.info("proxy", f"refunded_flag_share_{group}",
                   sample[f"sample_neg_{group}_refunded"].sum() / n if n else np.nan,
                   f"sanity check on {n} sampled negative reviews ({label}); NOT a refund rate")
    check_everything(audit, games, counts, timeline, achievements, args.smoke)

    games.to_parquet(features_path, index=False)
    write_csv(timeline, tables_dir / "cyberpunk_review_timeline.csv")
    write_csv(pd.DataFrame(audit.rows, columns=["section", "metric", "value", "status", "note"]),
              tables_dir / "api_fetch_audit.csv")
    print_audit(audit)
    print(f"[OK] {len(games)} games -> {features_path.name}")


if __name__ == "__main__":
    main()

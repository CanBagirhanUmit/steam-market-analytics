"""Cyberpunk 2077: quarterly reviews vs official revenue, and the recovery around updates.

Usage (from the project root, after src.fetch_asof_reviews):
    .venv/Scripts/python.exe -m src.cyberpunk_case_study            # writes to outputs/
    .venv/Scripts/python.exe -m src.cyberpunk_case_study --smoke    # fetched days only

Everything here is descriptive. The <2h share is a refund-zone PROXY, not a refund rate. On the
first days after launch it is high mechanically, because few players could have passed 2 hours,
so it is always shown next to the same share among positive reviews.
"""

import argparse
import sqlite3
from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config as cfg
from src.build_warehouse import Audit
from src.cluster_archetypes import BLUE, GRAY, GRID, INK, MUTED, PLOT_STYLE, save_figure
from src.fetch_asof_reviews import (EVENT_SERIES, event_days, halt_phases, language_jobs,
                                    load_cdpr, load_ground_truth)
from src.retention_features import output_dirs, print_audit, wilson, write_csv

COUNTS = ["positive", "negative", "positive_lt2h", "negative_lt2h"]
PARTIAL_QUARTER = "2020Q4"   # 22 days of sales plus pre-orders and launch provisions
SUBSCRIPTION_QUARTER = "2025Q3"  # PlayStation Plus deal: revenue without Steam reviews
MAX_DRIFT = 0.01             # daily and monthly counts were fetched on different days


# ---------------------------------------------------------------- inputs

def load_series(series: str) -> pd.DataFrame:
    """One row per window with total and <2h counts, indexed by its first day (UTC)."""
    con = sqlite3.connect(f"{cfg.API_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        raw = pd.read_sql(
            "SELECT date(window_start, 'unixepoch') AS day, playtime_max_hours IS NOT NULL AS "
            "early, positive, negative FROM review_counts WHERE appid = ? AND series = ?",
            con, params=(cfg.CYBERPUNK_APPID, series))
    finally:
        con.close()
    wide = raw.pivot(index="day", columns="early", values=["positive", "negative"])
    out = pd.DataFrame({name + suffix: wide.get((name, early))
                        for early, suffix in ((0, ""), (1, "_lt2h"))
                        for name in ("positive", "negative")}, index=wide.index)
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def add_shares(table: pd.DataFrame) -> pd.DataFrame:
    """Sentiment, <2h shares and the negative-minus-positive gap, with 95% intervals.

    Intervals treat reviews as independent, so they are narrower than the real uncertainty.
    """
    t = table.copy()
    t["reviews"] = t["positive"] + t["negative"]
    t["positive_share"] = t["positive"] / t["reviews"]
    t["positive_share_low"], t["positive_share_high"] = wilson(t["positive"], t["reviews"])
    neg, pos = t["negative_lt2h"] / t["negative"], t["positive_lt2h"] / t["positive"]
    neg_low, neg_high = wilson(t["negative_lt2h"], t["negative"])
    pos_low, pos_high = wilson(t["positive_lt2h"], t["positive"])
    t["neg_lt2h_share"], t["pos_lt2h_share"], t["lt2h_gap"] = neg, pos, neg - pos
    # Newcombe interval for a difference of two proportions.
    t["lt2h_gap_low"] = t["lt2h_gap"] - np.sqrt((neg - neg_low) ** 2 + (pos_high - pos) ** 2)
    t["lt2h_gap_high"] = t["lt2h_gap"] + np.sqrt((neg_high - neg) ** 2 + (pos - pos_low) ** 2)
    return t


# ---------------------------------------------------------------- quarterly alignment

def quarterly_table(monthly: pd.DataFrame, finance: pd.DataFrame, events: pd.DataFrame,
                    audit: Audit) -> pd.DataFrame:
    grouped = monthly.groupby(monthly.index.to_period("Q").astype(str))
    totals = grouped[COUNTS].sum()
    totals["months"] = grouped.size()
    totals["cumulative_steam_reviews"] = (totals["positive"] + totals["negative"]).cumsum()
    out = finance.drop(columns=["milestone_event", "cumulative_cp2077_units_m", "notes",
                                "source_url", "date_marker"])
    out = out.merge(totals, left_on="period", right_index=True, how="left", validate="1:1")
    bad = int((out["months"] != np.where(out["period"] == PARTIAL_QUARTER, 1, 3)).sum())
    audit.check("quarterly", "quarters_with_missing_months", bad == 0, bad)
    units = events.dropna(subset=["cumulative_cp2077_units_m"])
    out["latest_disclosed_units_m"] = out["period"].map(
        units.groupby("period")["cumulative_cp2077_units_m"].last())
    out["is_partial_launch_quarter"] = (out["period"] == PARTIAL_QUARTER).astype(int)
    return add_shares(out).drop(columns="months")


def shifted_rho(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman rho and a circular-shift p-value, which respects each series' own trend."""
    rho = stats.spearmanr(x, y)[0]
    shifts = [stats.spearmanr(np.roll(x, s), y)[0] for s in range(len(x))]  # shift 0 = observed
    return rho, float(np.mean(np.abs(shifts) >= abs(rho) - 1e-12))


def correlations(quarters: pd.DataFrame) -> pd.DataFrame:
    logs = np.log(quarters[["reviews", "red_segment_revenue_pln_m"]])
    samples = {"full_quarters": [PARTIAL_QUARTER],
               f"full_quarters_without_{SUBSCRIPTION_QUARTER}": [PARTIAL_QUARTER,
                                                                 SUBSCRIPTION_QUARTER],
               f"including_{PARTIAL_QUARTER}": []}
    rows = []
    for measure, table in (("level", logs), ("quarter_on_quarter_change", logs.diff())):
        for sample, left_out in samples.items():
            drop = quarters["period"].isin(left_out)
            if measure != "level":  # a change also depends on the quarter before it
                drop |= drop.shift(fill_value=False)
            data = table[~drop].dropna()
            rho, p = shifted_rho(*data.to_numpy().T)
            rows.append({"measure": measure, "sample": sample, "quarters": len(data),
                         "spearman_rho": rho, "p_circular_shift": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- event windows

def pooled(name: str, phase: str, data: pd.DataFrame, start, end) -> dict:
    """Counts summed over the fetched windows that start in [start, end]."""
    part = data.loc[pd.Timestamp(start):pd.Timestamp(end)]
    return {"event": name, "phase": phase, "start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}",
            "days": (end - start).days + 1, "windows_fetched": len(part),
            **part[COUNTS].sum().to_dict()}


def event_table(daily: pd.DataFrame, launch: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    day = timedelta(days=1)
    start = datetime.fromisoformat(cfg.CYBERPUNK_DAILY_START)
    split = start + cfg.LAUNCH_MECHANICAL_DAYS * day
    rows = [pooled("Launch", f"days_1_{cfg.LAUNCH_MECHANICAL_DAYS}_mechanical", launch, start,
                   split - day),
            pooled("Launch", f"days_{cfg.LAUNCH_MECHANICAL_DAYS + 1}_{cfg.CYBERPUNK_DAILY_DAYS}",
                   launch, split, start + (cfg.CYBERPUNK_DAILY_DAYS - 1) * day)]
    for name, (first, last) in cfg.CYBERPUNK_EVENTS.items():
        days = event_days(first, last)
        first, last = datetime.fromisoformat(first), datetime.fromisoformat(last)
        rows.append(pooled(name, "before", daily, days[0], first - day))
        if last > first:  # between two linked anchors: neither clean before nor after
            rows.append(pooled(name, "between", daily, first, last - day))
        rows.append(pooled(name, "after", daily, last, days[-1]))
        if name == cfg.SALES_HALT_EVENT:
            rows += [pooled(name, phase, daily, begin, stop - day)
                     for phase, (begin, stop) in halt_phases().items() if phase != "before"]
    end = monthly.index.max() + pd.offsets.MonthEnd(0)
    rows.append(pooled("Latest 12 months", "steady_state", monthly,
                       monthly.index.max() - pd.DateOffset(months=11), end))
    table = add_shares(pd.DataFrame(rows))
    table["reviews_per_day"] = table["reviews"] / table["days"]
    before = table[table["phase"] == "before"].set_index("event")
    after = table["phase"].str.startswith("after")
    for column, source, relative in (("volume_ratio_vs_before", "reviews_per_day", True),
                                     ("positive_share_change", "positive_share", False),
                                     ("lt2h_gap_change", "lt2h_gap", False)):
        base = table["event"].map(before[source])
        table[column] = (table[source] / base if relative else table[source] - base).where(after)
    return table


def spike_languages(daily: pd.DataFrame) -> pd.DataFrame:
    """Who wrote the reviews in the Patch 1.5 window, before and after the sales halt."""
    con = sqlite3.connect(f"{cfg.API_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        stored = pd.read_sql("SELECT job_id, positive, negative FROM review_counts", con)
    finally:
        con.close()
    counts = stored.set_index("job_id")
    jobs = {(j.language, j.start): j.job_id for j in language_jobs()}
    rows = []
    for phase, (start, stop) in halt_phases().items():
        total = daily.loc[start:stop - timedelta(days=1), ["positive", "negative"]].sum()
        rest = total.copy()
        parts = {}
        for language in cfg.SPIKE_LANGUAGES:
            job_id = jobs[(language, int(pd.Timestamp(start, tz="UTC").timestamp()))]
            parts[language] = counts.loc[job_id]
            rest -= parts[language]
        for language, part in {"all": total, **parts, "all_other": rest}.items():
            rows.append({"phase": phase, "start": f"{start:%Y-%m-%d}", "days": (stop - start).days,
                         "language": language, "positive": int(part["positive"]),
                         "negative": int(part["negative"]),
                         "positive_share": part["positive"] / part.sum(),
                         "share_of_negatives": part["negative"] / total["negative"]})
    return pd.DataFrame(rows)


def check_daily_against_monthly(daily, monthly, audit: Audit) -> None:
    """Every calendar month fully covered by daily windows must match the monthly request."""
    months = daily.index.to_period("M")
    worst, compared = 0.0, 0
    for month in months.unique():
        part = daily[months == month]
        if len(part) == month.days_in_month:
            total = monthly.loc[month.start_time, ["positive", "negative"]].sum()
            worst = max(worst, abs(part[["positive", "negative"]].sum().sum() / total - 1))
            compared += 1
    audit.check("events", "daily_vs_monthly_drift", worst <= MAX_DRIFT, worst,
                f"{compared} full month(s) compared, limit {MAX_DRIFT:.0%}")


# ---------------------------------------------------------------- figures

def draw_figures(monthly, quarters, links, folder, note: str) -> None:
    plt.rcParams.update(PLOT_STYLE)
    m = add_shares(monthly)
    middle = m.index + pd.Timedelta(days=14)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True, layout="constrained")
    axes[0].plot(middle, m["reviews"] / 1000, color=BLUE, lw=2)  # bars mislead on a log axis
    axes[0].set(yscale="log", title="Steam reviews per month (thousands, log scale)")
    axes[0].yaxis.set_major_formatter("{x:g}")
    axes[1].plot(middle, 100 * m["positive_share"], color=BLUE, lw=2)
    axes[1].set(title="Positive reviews (%)", ylim=(None, 100))
    axes[2].plot(middle, 100 * m["neg_lt2h_share"], color=BLUE, lw=2, label="Negative reviews")
    axes[2].plot(middle, 100 * m["pos_lt2h_share"], color=MUTED, lw=2, ls="--",
                 label="Positive reviews")
    axes[2].set(title="Reviews written within 2 hours of playtime (%): proxy, not a refund rate",
                ylim=(0, None))
    axes[2].legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    for ax in axes:
        ax.axvspan(pd.Timestamp("2020-12-01"), pd.Timestamp("2021-01-01"), color=GRID, zorder=0)
        for first, _ in cfg.CYBERPUNK_EVENTS.values():
            ax.axvline(pd.Timestamp(first), color=INK, lw=1, ls=":")
    top = axes[0].get_ylim()[1]
    axes[0].set_ylim(top=top * 2.2)
    labels = [("2020-12-10", "Launch"), *((f, n) for n, (f, _) in cfg.CYBERPUNK_EVENTS.items())]
    halt = pd.Timestamp(cfg.SALES_HALT_DATE)
    axes[1].annotate("March 2022: sales halt in Russia\nand Belarus, review spike",
                     (halt + pd.Timedelta(days=12), 100 * m.loc["2022-03-01", "positive_share"]),
                     xytext=(12, 2), textcoords="offset points", fontsize=8, va="center")
    for when, name in labels:
        axes[0].annotate(name.replace(" + ", " +\n"), (pd.Timestamp(when), top * 2),
                         xytext=(4, 0), textcoords="offset points", va="top", fontsize=8)
    fig.suptitle(f"Cyberpunk 2077 on Steam: launch to recovery{note}\nShaded launch month: the "
                 "<2h share starts high mechanically and is not a baseline", x=0.01, ha="left")
    save_figure(fig, folder, "cyberpunk_recovery_timeline")

    fig = plt.figure(figsize=(11, 5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
    at = np.arange(len(quarters))
    colors = [GRAY if q == PARTIAL_QUARTER else BLUE for q in quarters["period"]]
    for row, (column, scale, title) in enumerate([
            ("reviews", 1000, "Steam reviews per quarter (thousands)"),
            ("red_segment_revenue_pln_m", 1, "CD PROJEKT RED segment revenue (PLN m)")]):
        ax = fig.add_subplot(grid[row, 0])
        ax.bar(at, quarters[column] / scale, color=colors)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(at[::4], quarters["period"][::4])
    ax = fig.add_subplot(grid[:, 1])
    full = quarters[quarters["period"] != PARTIAL_QUARTER]
    ax.scatter(full["reviews"] / 1000, full["red_segment_revenue_pln_m"], s=32, color=BLUE,
               ec="white", lw=0.5)
    notable = full[full["period"].isin([SUBSCRIPTION_QUARTER, "2023Q3", "2023Q4"])]
    for q in notable.itertuples():
        ax.annotate(q.period, (q.reviews / 1000, q.red_segment_revenue_pln_m), xytext=(5, 4),
                    textcoords="offset points", fontsize=8)
    level = links.iloc[0]
    ax.set(xlabel="Steam reviews (thousands)", ylabel="RED segment revenue (PLN m)",
           title=f"{level['quarters']} full quarters, Spearman rho = {level['spearman_rho']:.2f}")
    fig.suptitle(f"Cyberpunk 2077 reviews and official revenue{note}\nGray = partial launch "
                 "quarter, left out of the correlation. Revenue also includes The Witcher.",
                 x=0.01, ha="left")
    save_figure(fig, folder, "cyberpunk_reviews_vs_revenue")


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true",
                        help="accept missing event days; write to the smoke folder")
    args = parser.parse_args()
    tables_dir, figures_dir, _ = output_dirs(args.smoke)
    audit = Audit()
    load_ground_truth(audit)  # same input checks as the calibration
    finance, events = load_cdpr(audit)
    monthly, launch, daily = map(load_series, ("cp_monthly", "cp_daily", EVENT_SERIES))

    for name, table in (("monthly", monthly), ("launch", launch), ("events", daily)):
        nulls = int(table.isna().sum().sum())
        audit.check(name, "windows_without_both_requests", nulls == 0, nulls)
        above = int(((table["positive_lt2h"] > table["positive"])
                     | (table["negative_lt2h"] > table["negative"])).sum())
        audit.check(name, "lt2h_above_total", above == 0, above)
    wanted = {d for pair in cfg.CYBERPUNK_EVENTS.values() for d in event_days(*pair)}
    missing = len(wanted - set(daily.index.to_pydatetime()))
    if args.smoke:
        audit.info("events", "days_not_fetched_yet", missing, "smoke run accepts gaps")
    else:
        audit.check("events", "days_not_fetched", missing == 0, missing,
                    "run src.fetch_asof_reviews")
    if audit.failures:
        print_audit(audit)
    check_daily_against_monthly(daily, monthly, audit)

    quarters = quarterly_table(monthly, finance, events, audit)
    links = correlations(quarters)
    windows = event_table(daily, launch, monthly)
    if args.smoke:  # volumes per day are meaningless with gaps
        windows[["reviews_per_day", "volume_ratio_vs_before"]] = np.nan
    integers = {c: "Int64" for c in [*COUNTS, "reviews"]}
    write_csv(quarters.round(4).astype(integers), tables_dir / "cyberpunk_quarterly.csv")
    write_csv(links.round(4), tables_dir / "cyberpunk_correlations.csv")
    write_csv(windows.round(4).astype(integers), tables_dir / "cyberpunk_event_windows.csv")
    if not args.smoke:
        languages = spike_languages(daily)
        negatives = int((languages["negative"] < 0).sum())
        audit.check("events", "language_counts_above_total", negatives == 0, negatives)
        write_csv(languages.round(4), tables_dir / "cyberpunk_review_spike_languages.csv")
        print(languages.round(3).to_string(index=False))
    draw_figures(monthly, quarters, links, figures_dir, " (SMOKE)" if args.smoke else "")

    size = sum(f.stat().st_size for f in tables_dir.glob("*.csv"))
    audit.check("export", "app_data_bytes", size <= cfg.MAX_APP_DATA_BYTES, size,
                f"limit {cfg.MAX_APP_DATA_BYTES:,}")
    print_audit(audit)
    print(links.round(3).to_string(index=False))
    shown = ["event", "phase", "days", "windows_fetched", "reviews", "reviews_per_day",
             "positive_share", "neg_lt2h_share", "pos_lt2h_share", "lt2h_gap", "lt2h_gap_low",
             "lt2h_gap_high"]
    print(windows[shown].round(3).to_string(index=False))
    print(f"[OK] {len(quarters)} quarters and {len(windows)} windows exported")


if __name__ == "__main__":
    main()

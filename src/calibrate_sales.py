"""Calibrate official unit sales against Steam reviews; export tables and figures.

Usage (from the project root, after src.fetch_asof_reviews):
    .venv/Scripts/python.exe -m src.calibrate_sales            # writes to outputs/
    .venv/Scripts/python.exe -m src.calibrate_sales --smoke    # catalog counts, smoke folder

The target is official units on ALL platforms, so units per review is not a Steam sales
multiplier. PC-only titles never enter the fit; they are reported as reference points.
"""

import argparse
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as cfg
from src.build_warehouse import Audit
from src.cluster_archetypes import BLUE, GRAY, INK, MUTED, PLOT_STYLE, save_figure
from src.fetch_asof_reviews import ASOF_SERIES, asof_jobs, load_cdpr, load_ground_truth
from src.retention_features import output_dirs, print_audit, write_csv

ALPHAS = np.logspace(-2, 3, 21)
FEATURES = ["log_reviews", "log_price", "release_year"]
BOOTSTRAPS = 5000
MAX_SMALL_DRIFT = 0.01       # reviews get deleted between two fetches
RIDGE, MULTIPLIER, FIXED, NO_SIGNAL = ("ridge", "refit_median_multiplier",
                                       "fixed_multiplier", "no_signal_median")
MODEL_LABELS = {RIDGE: "Ridge regression", MULTIPLIER: "Refitted median multiplier",
                FIXED: f"Fixed {cfg.SALES_PER_REVIEW_ASSUMPTION}x multiplier",
                NO_SIGNAL: "Median units (no signal)"}
# Titles of one franchise share fans and platforms, so one validation scheme holds out whole
# franchises. Matched against the start of the official title; anything else stands alone.
FRANCHISES = ("Monster Hunter", "Resident Evil", "Street Fighter", "Dead Rising")


def franchise(title: str) -> str:
    return next((f for f in FRANCHISES if title.startswith(f)), title)


def read_counts(truth: pd.DataFrame) -> pd.DataFrame:
    """Add reviews_asof_steam and reviews_asof_all (missing until fetched)."""
    con = sqlite3.connect(f"{cfg.API_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        stored = pd.read_sql("SELECT job_id, positive + negative AS reviews FROM review_counts",
                             con).set_index("job_id")["reviews"]
    finally:
        con.close()
    out = truth.copy()
    jobs = asof_jobs(truth)
    for series in ASOF_SERIES:
        values = {j.appid: stored.get(j.job_id) for j in jobs if j.series == series}
        out[f"reviews_{series}"] = pd.to_numeric(out["appid"].map(values))
    return out


def check_cyberpunk_total(games: pd.DataFrame, audit: Audit) -> None:
    """The as-of count must lie between the monthly series' totals before and after that date."""
    row = games[games["appid"] == cfg.CYBERPUNK_APPID].iloc[0]
    if pd.isna(row["reviews_asof_steam"]):
        return
    con = sqlite3.connect(f"{cfg.API_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        low, high = con.execute(
            "SELECT SUM((positive + negative) * (date(window_end, 'unixepoch') <= :day)), "
            "SUM(positive + negative) FROM review_counts WHERE series = 'cp_monthly' AND "
            "appid = :appid AND playtime_max_hours IS NULL AND "
            "date(window_start, 'unixepoch') <= :day",
            {"day": row["as_of_date"], "appid": cfg.CYBERPUNK_APPID}).fetchone()
    finally:
        con.close()
    ok = low * (1 - MAX_SMALL_DRIFT) <= row["reviews_asof_steam"] <= high * (1 + MAX_SMALL_DRIFT)
    audit.check("counts", "cyberpunk_asof_vs_monthly", ok, row["reviews_asof_steam"],
                f"expected {low:,.0f} to {high:,.0f}")


# ---------------------------------------------------------------- models

def design(games: pd.DataFrame, reviews: str) -> pd.DataFrame:
    return pd.DataFrame({"log_reviews": np.log(games[reviews]),
                         "log_price": np.log(games["list_price_est"]),
                         "release_year": games["release_year"].astype(float)})


def fit_ridge(x: pd.DataFrame, y: np.ndarray):
    # RidgeCV picks alpha by leave-one-out inside the training games only.
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(x, y)


def out_of_fold(games: pd.DataFrame, reviews: str, splitter, groups=None) -> pd.DataFrame:
    """Log-unit predictions for games the model did not see."""
    x, y = design(games, reviews), np.log(games["official_units_millions"].to_numpy() * 1e6)
    log_reviews = x["log_reviews"].to_numpy()
    pred = pd.DataFrame(np.nan, index=games.index, columns=list(MODEL_LABELS))
    for train, test in splitter.split(x, y, groups):
        rows = games.index[test]
        pred.loc[rows, RIDGE] = fit_ridge(x.iloc[train], y[train]).predict(x.iloc[test])
        pred.loc[rows, MULTIPLIER] = np.median(y[train] - log_reviews[train]) + log_reviews[test]
        pred.loc[rows, NO_SIGNAL] = np.median(y[train])
    pred[FIXED] = np.log(cfg.SALES_PER_REVIEW_ASSUMPTION) + log_reviews
    return pred


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    """y and pred are natural logs of units; arrays may carry a leading bootstrap axis."""
    units, guess = np.exp(y), np.exp(pred)
    ape = np.abs(guess / units - 1)

    def r2(actual, fitted):
        centre = actual.mean(-1, keepdims=True)
        return 1 - ((actual - fitted) ** 2).sum(-1) / ((actual - centre) ** 2).sum(-1)

    return {"mape": ape.mean(-1), "median_ape": np.median(ape, -1),
            "r2_log": r2(y, pred), "r2_units": r2(units, guess),
            "median_pred_to_actual": np.exp(np.median(pred - y, -1))}


def evaluate(games: pd.DataFrame, reviews: str, scenario: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics for both validation schemes, plus the leave-one-out predictions."""
    y = np.log(games["official_units_millions"].to_numpy() * 1e6)
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    draws = rng.integers(0, len(games), (BOOTSTRAPS, len(games)))
    model = fit_ridge(design(games, reviews), y)
    coefs = dict(zip([f"coef_{f}" for f in FEATURES], model[-1].coef_ / model[0].scale_))
    rows, first = [], None
    for scheme, splitter in {"leave_one_out": LeaveOneOut(),
                             "leave_one_franchise_out": LeaveOneGroupOut()}.items():
        groups = games["franchise"] if isinstance(splitter, LeaveOneGroupOut) else None
        pred = out_of_fold(games, reviews, splitter, groups)
        first = pred if first is None else first
        baseline = np.abs(pred[MULTIPLIER].to_numpy() - y)
        for name in MODEL_LABELS:
            p = pred[name].to_numpy()
            row = {"scenario": scenario, "validation": scheme, "model": name, "n": len(games),
                   **score(y, p)}
            boot = score(y[draws], p[draws])
            for metric in ("mape", "r2_log"):
                row[f"{metric}_low"], row[f"{metric}_high"] = np.quantile(boot[metric],
                                                                        [0.025, 0.975])
            # Below 0: smaller absolute log error than the refitted multiplier, same games.
            gain = np.abs(p - y) - baseline
            row["log_error_vs_multiplier"] = gain.mean()
            row["log_error_vs_multiplier_low"], row["log_error_vs_multiplier_high"] = (
                np.quantile(gain[draws].mean(1), [0.025, 0.975]))
            if name == RIDGE:  # fitted on all games of the scenario, original feature units
                row |= coefs | {"ridge_alpha": model[-1].alpha_}
            rows.append(row)
    return pd.DataFrame(rows), first


def scenarios(multi: pd.DataFrame, main: str) -> dict[str, tuple[pd.DataFrame, str]]:
    headline = multi.copy()
    headline.loc[headline["appid"] == cfg.MHW_APPID,
                 "official_units_millions"] = cfg.MHW_UNITS_EXCL_MASTER_EDITION
    strong = ~multi["appid"].isin(cfg.WEAK_MATCH_APPIDS)
    out = {"primary": (multi, main), "mhw_22_50m": (headline, main),
           "without_weak_matches": (multi[strong], main),
           "mhw_22_50m_without_weak_matches": (headline[strong], main)}
    if main != "reviews_catalog":
        out |= {"steam_purchase_reviews": (multi, "reviews_asof_steam"),
                "catalog_review_counts": (multi, "reviews_catalog")}
    return out


# ---------------------------------------------------------------- PC reference points

def pc_references(games: pd.DataFrame, events: pd.DataFrame, main: str) -> pd.DataFrame:
    """Units per review where the official figure is PC-only. Descriptive: never fitted."""
    rows = [{"reference": g.game_title, "as_of_date": g.as_of_date,
             "pc_units_millions": g.official_units_millions, "review_scope": scope,
             "reviews": getattr(g, column), "units_are_derived": 0}
            for g in games[games["platform_scope"] == "pc_only"].itertuples()
            for scope, column in ([("steam_purchases", "reviews_asof_steam"),
                                   ("all_purchases", "reviews_asof_all")]
                                  if main != "reviews_catalog" else [("catalog", main)])]
    # Cyberpunk at the end of 2020: official units times the official PC share of units.
    row = events[events["notes"].str.contains("PC share", na=False)].iloc[0]
    share = float(pd.Series([row["notes"]]).str.extract(r"PC share of 2020 units (\d+)%")[0][0]) / 100
    con = sqlite3.connect(f"{cfg.API_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        reviews = con.execute(
            "SELECT SUM(positive + negative) FROM review_counts WHERE series = 'cp_monthly' AND "
            "appid = ? AND playtime_max_hours IS NULL AND date(window_end, 'unixepoch') <= ?",
            (cfg.CYBERPUNK_APPID, row["date_marker"])).fetchone()[0]
    finally:
        con.close()
    rows.append({"reference": "Cyberpunk 2077 (end of 2020)", "as_of_date": row["date_marker"],
                 "pc_units_millions": row["cumulative_cp2077_units_m"] * share,
                 "review_scope": "steam_purchases", "reviews": reviews, "units_are_derived": 1})
    out = pd.DataFrame(rows)
    out["pc_units_per_review"] = out["pc_units_millions"] * 1e6 / out["reviews"]
    return out


# ---------------------------------------------------------------- figures

def draw_figures(multi, references, metrics, folder, note: str) -> None:
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.3), sharex=True, sharey=True,
                             layout="constrained")
    actual = multi["official_units_millions"]
    table = metrics[(metrics["scenario"] == "primary")
                    & (metrics["validation"] == "leave_one_out")].set_index("model")
    for ax, name in zip(axes, (FIXED, MULTIPLIER, RIDGE)):
        ax.plot([0.02, 200], [0.02, 200], color=MUTED, lw=1, ls="--")
        ax.scatter(actual, multi[f"predicted_{name}"], s=30, color=BLUE, ec="white", lw=0.5)
        row = table.loc[name]
        ax.set(title=f"{MODEL_LABELS[name]}\nMAPE {row['mape']:.0%}, "
                     f"R\N{SUPERSCRIPT TWO} (log) {row['r2_log']:.2f}",
               xscale="log", yscale="log", xlabel="official units, all platforms (millions)")
    low = min(actual.min(), *(multi[f"predicted_{n}"].min() for n in (FIXED, MULTIPLIER, RIDGE)))
    high = max(actual.max(), *(multi[f"predicted_{n}"].max() for n in (FIXED, MULTIPLIER, RIDGE)))
    axes[0].set(xlim=(low * 0.7, high * 1.4), ylim=(low * 0.7, high * 1.4),
                ylabel="predicted units (millions)")
    for ax in axes:
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter("{x:g}")
    fig.suptitle(f"Predicted vs official units, {len(multi)} multi-platform games, each held out "
                 f"in turn{note}", x=0.01, ha="left")
    save_figure(fig, folder, "calibration_predicted_vs_official")

    ranked = multi.sort_values("units_per_review", ascending=False)
    pc = references.sort_values("pc_units_per_review", ascending=False)
    labels = [*ranked["game_title"], *(f"{r.reference}, {r.review_scope.replace('_', ' ')}"
                                       for r in pc.itertuples())]
    values = [*ranked["units_per_review"], *pc["pc_units_per_review"]]
    y = [*range(len(ranked)), *range(len(ranked) + 1, len(ranked) + 1 + len(pc))]
    colors = [GRAY] * len(ranked) + [BLUE] * len(pc)
    fig, ax = plt.subplots(figsize=(8.6, 0.24 * len(y) + 1.5), layout="constrained")
    ax.scatter(values, y, s=36, color=colors, zorder=3)
    for value, at in zip(values, y):
        ax.annotate(f"{value:,.0f}", (value, at), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.axvline(cfg.SALES_PER_REVIEW_ASSUMPTION, color=MUTED, lw=1, ls="--")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set(xscale="log", ylim=(max(y) + 0.8, -0.8), xlabel="official units per Steam review "
           f"(log scale; dashed = {cfg.SALES_PER_REVIEW_ASSUMPTION}x assumption)")
    ax.xaxis.set_major_formatter("{x:g}")
    ax.set_title(f"Units per review: gray = all-platform units, blue = PC units{note}\n"
                 "Gray values include console sales, so they are not Steam multipliers", x=0)
    save_figure(fig, folder, "calibration_units_per_review")


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true",
                        help="use catalog review counts; write to the smoke folder")
    args = parser.parse_args()
    tables_dir, figures_dir, _ = output_dirs(args.smoke)
    audit = Audit()
    games = read_counts(load_ground_truth(audit))
    _, events = load_cdpr(audit)

    series = [f"reviews_{s}" for s in ASOF_SERIES]
    missing = int((~(games[series] > 0)).any(axis=1).sum())
    if args.smoke:
        audit.info("counts", "games_not_fetched_yet", missing, "smoke run uses catalog counts")
        main_reviews = "reviews_catalog"
    else:
        audit.check("counts", "games_without_asof_counts", missing == 0, missing,
                    "run src.fetch_asof_reviews")
        main_reviews = "reviews_asof_all"  # official units include keys sold outside Steam
    both = games.dropna(subset=series)
    audit.check("counts", "steam_purchases_above_all",
                (both[series[0]] <= both[series[1]] * (1 + MAX_SMALL_DRIFT)).all(),
                (both[series[0]] > both[series[1]] * (1 + MAX_SMALL_DRIFT)).sum())
    check_cyberpunk_total(games, audit)
    if audit.failures:
        print_audit(audit)

    games["franchise"] = games["game_title"].map(franchise)
    games["units_per_review"] = games["official_units_millions"] * 1e6 / games[main_reviews]
    multi = games[games["platform_scope"] == "multi_pc_console"].reset_index(drop=True)

    tables = []
    for name, (sample, reviews) in scenarios(multi, main_reviews).items():
        table, pred = evaluate(sample.reset_index(drop=True), reviews, name)
        tables.append(table)
        if name == "primary":
            for model in MODEL_LABELS:
                multi[f"predicted_{model}"] = np.exp(pred[model].to_numpy()) / 1e6
    metrics = pd.concat(tables, ignore_index=True)
    references = pc_references(games, events, main_reviews)

    predictions = [f"predicted_{m}" for m in MODEL_LABELS]
    export = games.merge(multi[["appid", *predictions]], on="appid", how="left", validate="1:1")
    export["weak_match"] = export["appid"].isin(cfg.WEAK_MATCH_APPIDS).astype(int)
    export = export.sort_values(["platform_scope", "official_units_millions"],
                                ascending=[True, False]).drop(columns="steam_name")
    export = export.astype({c: "Int64" for c in [*series, "reviews_catalog"]})
    audit.check("export", "rows", len(export) == len(games), len(export))
    bad = int((~np.isfinite(multi[predictions])).sum().sum())
    audit.check("export", "missing_held_out_predictions", bad == 0, bad)
    leaked = int(export.loc[export["platform_scope"] == "pc_only", predictions].notna().sum().sum())
    audit.check("export", "pc_only_games_in_the_fit", leaked == 0, leaked)

    write_csv(export.round(4), tables_dir / "calibration_games.csv")
    write_csv(metrics.round(4), tables_dir / "calibration_metrics.csv")
    write_csv(references.round(4), tables_dir / "pc_reference_multipliers.csv")
    draw_figures(multi, references, metrics, figures_dir, " (SMOKE)" if args.smoke else "")
    print_audit(audit)
    shown = ["scenario", "validation", "model", "n", "mape", "median_ape", "r2_log", "r2_units",
             "median_pred_to_actual"]
    print(metrics[shown].round(3).to_string(index=False))
    print(references.round(2).to_string(index=False))
    print(f"[OK] {len(multi)} multi-platform games calibrated on {main_reviews}")


if __name__ == "__main__":
    main()

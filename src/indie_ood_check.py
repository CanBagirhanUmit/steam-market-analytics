"""Stress-test the frozen Session 3 sales formula on three indie games. Nothing is fitted.

Usage (from the project root, after src.calibrate_sales):
    .venv/Scripts/python.exe -m src.indie_ood_check            # up to 8 requests, then scores
    .venv/Scripts/python.exe -m src.indie_ood_check --offline  # stored review counts only

The ridge coefficients come from calibration_metrics.csv. The intercept was not saved, but a
ridge with an unpenalised intercept passes through the training means, so it follows from the
committed tables by arithmetic. Three hand-picked successes show a mismatch; they cannot
estimate an error rate for indie games.
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd

from src import config as cfg
from src.build_warehouse import Audit
from src.retention_features import print_audit, write_csv

COLUMNS = ["appid", "game_label", "release_year", "official_units_millions", "units_scope",
           "platforms_covered", "as_of_date", "date_precision", "figure_type", "evidence",
           "source_url"]
# "total" = every platform the game was sold on at that date; "pc_subset" = PC copies only.
SCOPES = {"total", "pc_subset"}
FEATURES = ["log_reviews", "log_price", "release_year"]
OUTPUT = "indie_ood.csv"


def load_milestones(audit: Audit) -> pd.DataFrame:
    rows = pd.read_csv(cfg.INDIE_OOD_CSV, encoding="utf-8")
    if list(rows.columns) != COLUMNS:
        raise SystemExit(f"unexpected columns in {cfg.INDIE_OOD_CSV.name}")
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        catalog = pd.read_sql("SELECT appid, name AS steam_name, release_date, release_year AS "
                              "steam_year, list_price_est FROM v_outcome_games", con)
    finally:
        con.close()
    fitted = pd.read_csv(cfg.GROUND_TRUTH_CSV, encoding="utf-8-sig")["appid"]
    out = rows.merge(catalog, on="appid", how="left", validate="m:1")
    as_of = pd.to_datetime(out["as_of_date"], format="%Y-%m-%d", errors="coerce")
    for metric, bad in {
            "null_cells": out.isna().sum().sum(),
            "unknown_units_scope": (~out["units_scope"].isin(SCOPES)).sum(),
            "duplicate_milestones": out.duplicated(["appid", "units_scope"]).sum(),
            "games_already_in_the_fit": out["appid"].isin(fitted).sum(),
            "release_year_disagrees": (out["release_year"] != out["steam_year"]).sum(),
            "bad_as_of_dates": (~as_of.between(pd.to_datetime(out["release_date"]),
                                               pd.Timestamp(cfg.SNAPSHOT_DATE))).sum(),
            "non_positive_units": (~(out["official_units_millions"] > 0)).sum()}.items():
        audit.check("milestones", metric, int(bad) == 0, int(bad))
    return out


def fetch_counts(rows: pd.DataFrame, offline: bool) -> pd.DataFrame:
    """Reviews up to each milestone date, from steam_api.db; missing ones are requested."""
    from src.fetch_asof_reviews import ASOF_SERIES, asof_jobs
    from src.fetch_steam_api import SCHEMA, Client, StopRun, pending_jobs, run

    jobs = asof_jobs(rows.drop_duplicates(["appid", "as_of_date"]))
    con = sqlite3.connect(cfg.API_DB_PATH, timeout=30)
    try:
        con.executescript(SCHEMA)
        todo = pending_jobs(con, jobs)
        print(f"{len(jobs) - len(todo)} of {len(jobs)} requests already done")
        if todo and not offline:
            try:
                run(con, todo, Client())
            except (KeyboardInterrupt, StopRun) as exc:
                raise SystemExit(f"[STOPPED] {exc}; run the same command to resume") from exc
        if pending_jobs(con, jobs):
            raise SystemExit("[STOPPED] review counts are missing; run again without --offline")
        stored = dict(con.execute("SELECT job_id, positive + negative FROM review_counts"))
    finally:
        con.close()
    out = rows.copy()
    for series in ASOF_SERIES:
        out[f"reviews_{series}"] = [stored.get(f"{series}:{r.appid}:{r.as_of_date}")
                                    for r in rows.itertuples()]
    return out


def frozen_formula(audit: Audit) -> dict:
    """Session 3's ridge and median multiplier, rebuilt from its committed tables."""
    games = pd.read_csv(cfg.APP_DATA_DIR / "calibration_games.csv")
    games = games[games["platform_scope"] == "multi_pc_console"]
    table = pd.read_csv(cfg.APP_DATA_DIR / "calibration_metrics.csv").query(
        "scenario == 'primary' and validation == 'leave_one_out'").set_index("model")
    ridge = table.loc["ridge"]
    beta = ridge[[f"coef_{f}" for f in FEATURES]].to_numpy(float)
    x = design(games["reviews_asof_all"], games["list_price_est"], games["release_year"])
    y = np.log(games["official_units_millions"].to_numpy() * 1e6)
    intercept = y.mean() - x.mean(0) @ beta

    # A ridge solution satisfies Z'(y - prediction) = alpha * beta on standardised inputs Z.
    # Holding here shows that the rebuilt formula is the one Session 3 fitted.
    scale = x.std(0)
    gap = np.abs(((x - x.mean(0)) / scale).T @ (y - intercept - x @ beta)
                 - ridge["ridge_alpha"] * beta * scale).max()
    # The coefficients are saved to 4 decimals; this is the largest gap that rounding can cause.
    limit = 5e-5 * (len(games) + ridge["ridge_alpha"]) * scale.sum()
    audit.check("frozen", "ridge_optimality_gap", gap <= limit, gap, f"rounding allows {limit:.2g}")
    audit.check("frozen", "fitted_games", len(games) == ridge["n"], len(games))
    actual = games["official_units_millions"]
    for model in ("ridge", "refit_median_multiplier", "fixed_multiplier"):
        mape = (games[f"predicted_{model}"] / actual - 1).abs().mean()
        audit.check("frozen", f"{model}_mape_gap", abs(mape - table.loc[model, "mape"]) < 1e-4,
                    abs(mape - table.loc[model, "mape"]), f"MAPE {mape:.1%}")
    audit.info("frozen", "ridge_intercept", intercept)
    return {"intercept": intercept, "beta": beta,
            "median_multiplier": float(np.median(actual * 1e6 / games["reviews_asof_all"])),
            "range": {c: (games[c].min(), games[c].max())
                      for c in ("reviews_asof_all", "list_price_est", "release_year")}}


def design(reviews, price, year) -> np.ndarray:
    return np.column_stack([np.log(reviews.astype(float)), np.log(price), year.astype(float)])


def score(rows: pd.DataFrame, formula: dict) -> pd.DataFrame:
    """Predicted units and errors. Only "total" rows match what the ridge predicts."""
    out = rows.copy()
    units, total = out["official_units_millions"], out["units_scope"] == "total"
    x = design(out["reviews_asof_all"], out["list_price_est"], out["release_year"])
    out["units_per_review_all"] = units * 1e6 / out["reviews_asof_all"]
    out["units_per_review_steam"] = units * 1e6 / out["reviews_asof_steam"]
    predicted = {
        "ridge": np.exp(formula["intercept"] + x @ formula["beta"]) / 1e6,
        "refit_median_multiplier": formula["median_multiplier"] * out["reviews_asof_all"] / 1e6,
        "fixed_multiplier": cfg.SALES_PER_REVIEW_ASSUMPTION * out["reviews_asof_all"] / 1e6}
    for model, values in predicted.items():
        out[f"predicted_{model}"] = pd.Series(values, out.index).where(total)
        out[f"error_{model}"] = out[f"predicted_{model}"] / units - 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="never contact Steam")
    args = parser.parse_args()
    audit = Audit()
    rows = load_milestones(audit)
    if audit.failures:
        print_audit(audit)
    rows = fetch_counts(rows, args.offline)
    audit.check("counts", "missing", rows.filter(like="reviews_asof").notna().all(axis=None),
                rows.filter(like="reviews_asof").isna().sum().sum())
    audit.check("counts", "steam_purchases_above_all",
                (rows["reviews_asof_steam"] <= rows["reviews_asof_all"]).all(),
                (rows["reviews_asof_steam"] > rows["reviews_asof_all"]).sum())
    formula = frozen_formula(audit)
    total = rows[rows["units_scope"] == "total"]
    for column, (low, high) in formula["range"].items():
        audit.info("inputs", f"{column}_outside_fit", (~total[column].between(low, high)).sum(),
                   f"fitted range {low:,.6g} to {high:,.6g}")
    out = score(rows, formula)
    print_audit(audit)
    out = out.drop(columns=["steam_name", "steam_year", "release_date"])
    write_csv(out.round(4), cfg.APP_DATA_DIR / OUTPUT)
    shown = ["game_label", "units_scope", "as_of_date", "official_units_millions",
             "reviews_asof_steam", "reviews_asof_all", "units_per_review_steam",
             "units_per_review_all", *(c for c in out if c.startswith(("predicted_", "error_")))]
    print(out[shown].round(3).T.to_string())
    print(f"[OK] {len(out)} milestones scored with the frozen formula; nothing was fitted")


if __name__ == "__main__":
    main()

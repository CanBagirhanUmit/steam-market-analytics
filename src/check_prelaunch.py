"""Leakage and sanity checks for the pre-launch model. Fails loudly; changes no artifact.

Usage (from the project root, after src.train_prelaunch):
    .venv/Scripts/python.exe -m src.check_prelaunch

Writes outputs/app_data/prelaunch_checks.csv as the record of the run.
"""

import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config as cfg
from src.build_warehouse import Audit
from src.prelaunch_features import build, load_tables
from src.retention_features import print_audit, write_csv
from src.train_prelaunch import (FEATURES, LGBM, VALIDATION, features_hash, load, make_lgbm,
                                 parallel, predict, run_final_test, score, weighted_metrics)

SAMPLE = 200                  # games recomputed one by one
NULL_FITS = 24                # refits per kind of meaningless label
NULL_TOLERANCE = 0.05
MAX_SINGLE_FEATURE_AUC = 0.85  # a lone pre-launch signal this strong would be suspicious
TEST_METRICS = cfg.APP_DATA_DIR / "prelaunch_test_metrics.csv"


def check_columns(audit: Audit, table: pd.DataFrame) -> None:
    banned = set(cfg.PRELAUNCH_FORBIDDEN_FEATURES) & set(FEATURES)
    audit.check("allowlist", "forbidden_features_used", not banned, len(banned), ", ".join(banned))
    ablation = [f for f in FEATURES if f.startswith("abl_")]
    audit.check("allowlist", "ablation_inputs_in_main_model", not ablation, len(ablation))
    audit.check("allowlist", "duplicate_features", len(set(FEATURES)) == len(FEATURES),
                len(FEATURES) - len(set(FEATURES)), f"{len(FEATURES)} features")
    nulls = int(table[FEATURES].isna().sum().sum())
    audit.check("allowlist", "nulls", nulls == 0, nulls)
    infinite = int((~np.isfinite(table[FEATURES].to_numpy(float))).sum())
    audit.check("allowlist", "non_finite", infinite == 0, infinite)
    known = table[table["split"] != "test"]  # 2024 outcomes stay unread
    auc = {f: roc_auc_score(known["reached_hit"], known[f]) for f in FEATURES}
    top = max(auc, key=lambda f: abs(auc[f] - 0.5))
    value = max(auc[top], 1 - auc[top])
    audit.check("allowlist", "strongest_single_feature_auc", value < MAX_SINGLE_FEATURE_AUC, value,
                f"{top}, 2015-2023")


def check_splits(audit: Audit, table: pd.DataFrame, con) -> None:
    bounds = table.groupby("split")["release_date"].agg(["min", "max"])
    order = list(cfg.PRELAUNCH_SPLITS)
    gaps = [bounds.loc[a, "max"] < bounds.loc[b, "min"] for a, b in zip(order, order[1:])]
    audit.check("splits", "chronological", all(gaps), sum(gaps), " < ".join(order))
    audit.check("splits", "appid_overlap", table["appid"].is_unique, table["appid"].duplicated().sum())
    late = int((table["release_date"] > cfg.OUTCOME_CUTOFF).sum())
    audit.check("splits", "after_outcome_cutoff", late == 0, late)
    years = [y for span in cfg.PRELAUNCH_SPLITS.values() for y in span]
    source = pd.read_sql("SELECT appid, reached_hit, review_status, reviews_all_games "
                         "FROM v_outcome_games WHERE release_year BETWEEN ? AND ?",
                         con, params=(min(years), max(years)))
    audit.check("splits", "rows_match_warehouse", set(source["appid"]) == set(table["appid"]),
                len(table), "zero-review games are all kept")
    both = table.merge(source, on="appid", suffixes=("", "_db"))
    wrong = int((both["reached_hit"] != both["reached_hit_db"]).sum()
                + ((both["reviews_all_games"] >= cfg.HIT_REVIEWS) != both["reached_hit"]).sum())
    audit.check("splits", "target_mismatches", wrong == 0, wrong, f"hit = {cfg.HIT_REVIEWS}+ reviews")


def check_tags(audit: Audit, con) -> None:
    """Why tags are banned: having any tag is the same thing as having scraped reviews."""
    rows = pd.read_sql(
        "SELECT review_status, COUNT(*) AS n, SUM(appid IN (SELECT appid FROM app_tags)) AS tagged "
        "FROM v_outcome_games WHERE release_year BETWEEN 2015 AND 2023 GROUP BY review_status",
        con).set_index("review_status")
    for status, row in rows.iterrows():
        audit.info("tags", f"share_tagged__{status}", row["tagged"] / row["n"], f"{row['n']:,} games")


def check_brute_force(audit: Audit, table: pd.DataFrame, con) -> None:
    """Recompute history and crowding game by game in SQL, sharing no code with the builder."""
    busy = table[table["pub_prior_games"] > 0].sample(SAMPLE // 2, random_state=cfg.RANDOM_SEED)
    rest = table.drop(busy.index).sample(SAMPLE - len(busy), random_state=cfg.RANDOM_SEED)
    con.executescript(
        "CREATE TEMP TABLE paid AS SELECT g.appid, g.release_jd AS jd, m.reached_hit AS hit "
        "FROM v_paid_games g JOIN app_metrics m USING (appid);"
        "CREATE INDEX temp.ix_paid_jd ON paid(jd); CREATE INDEX temp.ix_paid_app ON paid(appid);")

    def one(sql, *args):
        return con.execute(sql, args).fetchone()

    lag, k = cfg.HISTORY_LAG_DAYS, cfg.HISTORY_PRIOR_GAMES
    wrong = {"studio_history": 0, "crowding": 0}
    for g in pd.concat([busy, rest]).itertuples():
        jd = int(g.release_jd)
        market = one("SELECT AVG(hit) FROM paid WHERE jd > ? AND jd <= ?",
                     jd - lag - cfg.MARKET_WINDOW_DAYS, jd - lag)[0]
        for role, prefix in (("developer", "dev"), ("publisher", "pub")):
            studios = con.execute("SELECT company_id FROM app_companies WHERE appid = ? AND role = ?",
                                  (int(g.appid), role)).fetchall()
            records = [one("SELECT COUNT(*), COALESCE(SUM(p.hit), 0) FROM app_companies c JOIN paid p "
                           "USING (appid) WHERE c.company_id = ? AND c.role = ? AND p.jd <= ?",
                           studio, role, jd - lag) for (studio,) in studios] or [(0, 0)]
            expected = (max(n for n, _ in records), max(h for _, h in records),
                        max((h + k * market) / (n + k) / market for n, h in records))
            actual = [getattr(g, f"{prefix}_{c}")
                      for c in ("prior_games", "prior_hits", "hit_rate_vs_market")]
            wrong["studio_history"] += not np.allclose(expected, actual)
        same, prior, year = (one("SELECT COUNT(*) FROM paid WHERE jd BETWEEN ? AND ?", *span)[0]
                             for span in ((jd, jd), (jd - 14, jd - 1), (jd - 365, jd - 1)))
        expected = ((same - 1) / (year / 365), prior / (year / 365 * 14))
        wrong["crowding"] += not np.allclose(expected, (g.crowding_same_day, g.crowding_prior_14d))
    for name, count in wrong.items():
        audit.check("lookahead", f"brute_force_{name}", count == 0, count,
                    f"mismatches over {SAMPLE} games")


def check_future(audit: Audit, table: pd.DataFrame, tables: dict) -> None:
    """Rewrite the future; features of earlier games must not move."""
    cut = int(table.loc[table["split"] == "train", "release_jd"].max())
    past = table[table["release_jd"] <= cut].set_index("appid")[FEATURES]

    def rebuilt(outcomes_after: int) -> pd.DataFrame:
        games = tables["games"]
        games = games[games["release_jd"] <= cut].copy()  # every later release is deleted
        flip = games["release_jd"] > outcomes_after       # and late outcomes are inverted
        games.loc[flip, "reached_hit"] = 1 - games.loc[flip, "reached_hit"]
        return build(tables | {"games": games}).set_index("appid")[FEATURES].loc[past.index]

    changed = int((rebuilt(cut - cfg.HISTORY_LAG_DAYS) != past).any(axis=1).sum())
    audit.check("lookahead", "games_changed_by_future_data", changed == 0, changed,
                f"of {len(past):,}; future deleted, last {cfg.HISTORY_LAG_DAYS} days of outcomes flipped")
    control = int((rebuilt(cut - 2 * cfg.HISTORY_LAG_DAYS) != past).any(axis=1).sum())
    audit.check("lookahead", "control_changed_by_past_outcomes", control > 0, control,
                "flipping usable outcomes must change features")


def check_null_labels(audit: Audit, data: dict, settings: dict) -> None:
    """Models trained on meaningless labels must have no skill on real 2023 outcomes.

    A leak would push ROC-AUC above 0.5, so the shuffled-label check is one-sided. Shuffled rare
    labels tend to land slightly below 0.5; coin-flip labels remove that class imbalance and
    are checked on both sides.
    """
    train, val, tuned = data["train"], data["val_b"], settings["tuned"][LGBM]

    def run(kind, seed):
        rng = np.random.default_rng(seed)
        labels = (rng.permutation(train["reached_hit"]) if kind == "shuffled"
                  else rng.integers(0, 2, len(train)))
        model = make_lgbm(tuned["params"], tuned["trees"]).fit(train[FEATURES], labels)
        return roc_auc_score(val["reached_hit"], predict(model, val))

    kinds = ("shuffled", "coin_flip")
    aucs = parallel(joblib.delayed(run)(kind, cfg.RANDOM_SEED + i)
                    for kind in kinds for i in range(NULL_FITS))
    for kind, values in zip(kinds, np.reshape(aucs, (2, NULL_FITS))):
        excess = values.mean() - 0.5
        ok = excess < NULL_TOLERANCE if kind == "shuffled" else abs(excess) < NULL_TOLERANCE
        audit.check("sanity", f"{kind}_label_roc_auc", ok, values.mean(),
                    f"mean of {NULL_FITS} fits, range {values.min():.3f}-{values.max():.3f}")


def check_bootstrap(audit: Audit, data: dict) -> None:
    """The fast bootstrap metrics must equal scikit-learn's, ties and weights included."""
    frame, rng = data["val_b"], np.random.default_rng(cfg.RANDOM_SEED)
    y, p = frame["reached_hit"], (frame["list_price"] / 100).round(2)  # heavily tied scores
    weights = rng.poisson(1, (5, len(frame)))
    fast = weighted_metrics(y, p, weights)
    exact = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score, "brier": brier_score_loss}
    gap = max(abs(fast[name][i] - metric(y, p, sample_weight=w))
              for name, metric in exact.items() for i, w in enumerate(weights))
    audit.check("sanity", "bootstrap_vs_sklearn", gap < 1e-9, gap, "largest gap")


def check_artifacts(audit: Audit, data: dict, settings: dict) -> None:
    audit.check("artifacts", "features_unchanged_since_training",
                settings["features_sha256"] == features_hash(), 1)
    models = joblib.load(cfg.PRELAUNCH_MODEL_PATH)
    named = all(list(m.feature_names_in_) == FEATURES for m in models.values())
    audit.check("artifacts", "saved_models_use_allowlist", named, len(models), "models")
    saved = pd.read_csv(cfg.APP_DATA_DIR / "prelaunch_validation_metrics.csv")
    gaps = []
    for row in saved.itertuples():
        frame = data[row.split]
        again = score(frame["reached_hit"], predict(models[row.model], frame),
                      settings["train_hit_rate"])
        gaps += [abs(again[m] - getattr(row, m)) for m in ("pr_auc", "roc_auc", "brier", "log_loss")]
    audit.check("artifacts", "saved_metrics_reproduced", max(gaps) < 1e-4, max(gaps), "largest gap")
    audit.check("artifacts", "shap_additivity_error", settings["shap_max_additivity_error"] < 1e-6,
                settings["shap_max_additivity_error"])

    leaked = [p.name for p in cfg.APP_DATA_DIR.glob("prelaunch_*.csv")
              if not p.name.startswith("prelaunch_test_")
              and "test" in set(pd.read_csv(p).get("split", []))]
    audit.check("test_set", "validation_files_with_2024_rows", not leaked, len(leaked))
    audit.info("test_set", "final_test_has_run", TEST_METRICS.exists())
    with tempfile.TemporaryDirectory() as folder:  # rehearsal on 2023: same code path, no 2024
        rehearsal = run_final_test("val_b", Path(folder))
        reference = saved[saved["split"] == "val_b"]["pr_auc"].to_numpy()
        gap = float(np.abs(rehearsal["pr_auc"].to_numpy() - reference).max())
        audit.check("test_set", "final_test_rehearsal_gap", gap < 1e-4, gap, "2023 data, 2024 unread")
        try:
            run_final_test("val_b", Path(folder))
            locked = False
        except SystemExit:
            locked = True
    audit.check("test_set", "second_run_refused", locked, locked)

    size = sum(p.stat().st_size for p in (cfg.ROOT / "outputs").rglob("*") if p.is_file())
    audit.check("artifacts", "outputs_bytes", size < cfg.MAX_OUTPUTS_BYTES, size, "limit 5 MB")
    audit.info("artifacts", "model_file_bytes", cfg.PRELAUNCH_MODEL_PATH.stat().st_size)
    ignored = subprocess.run(["git", "check-ignore", "-q", str(cfg.PRELAUNCH_FEATURES_PATH)],
                             cwd=cfg.ROOT).returncode == 0
    audit.check("artifacts", "feature_parquet_gitignored", ignored, ignored)


def main() -> None:
    audit = Audit()
    table = pd.read_parquet(cfg.PRELAUNCH_FEATURES_PATH)
    data = load(("train", *VALIDATION))
    settings = json.loads(cfg.PRELAUNCH_SETTINGS_PATH.read_text(encoding="utf-8"))
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        check_columns(audit, table)
        check_splits(audit, table, con)
        check_tags(audit, con)
        check_brute_force(audit, table, con)
    finally:
        con.close()
    check_future(audit, table, load_tables())
    check_null_labels(audit, data, settings)
    check_bootstrap(audit, data)
    check_artifacts(audit, data, settings)
    record = pd.DataFrame(audit.rows, columns=["section", "check", "value", "status", "note"])
    write_csv(record.round(6), cfg.APP_DATA_DIR / "prelaunch_checks.csv")
    print_audit(audit)
    print(f"[OK] {(record['status'] == 'pass').sum()} checks passed")


if __name__ == "__main__":
    main()

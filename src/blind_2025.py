"""The 2025 blind test: predictions first, outcomes later, one scoring run.

Usage (from the project root):
    .venv/Scripts/python.exe -m src.blind_2025 --rehearse   # 2024 through the same code; writes nothing
    .venv/Scripts/python.exe -m src.blind_2025 --predict    # after committing the rules and the pilot
    .venv/Scripts/python.exe -m src.blind_2025 --score      # once, after the 2025 download

Nothing is fitted or chosen here. The frozen Session 4 models, the 2023 calibrator and tau* are
applied as they are. The rules are in PREREGISTRATION_2025.md.
"""

import argparse
import hashlib
import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config as cfg
from src.calibrate_decide import (calibration_table, load_frozen, policies, policy_table, reliability, sensitivity,
                                  top_share)
from src.decision import apply_calibrator
from src.fetch_outcomes import FIRST_LONG, FIRST_SHORT, GROUPS, TOTAL, TOTAL_STEAM, outcomes, pilot_result
from src.prelaunch_features import build, load_tables
from src.prereg import (RULE_FILES, committed_at, git, name_of, require_blind_record, require_committed,
                        text_sha)
from src.retention_features import write_csv
from src.train_prelaunch import LGBM, LOGREG, MIN_HITS, cluster_weights, interval, predict, score, weighted_metrics

OUTCOME_COLUMNS = ["reached_hit", "reviews_all_games", "review_status"]
MODELS = (LOGREG, LGBM)
RESULTS = ("metrics", "calibration", "reliability", "policies", "sensitivity", "segments", "labels",
           "pass_marks", "scored_games", "left_out", "left_out_games", "left_out_bounds")
REASONS = ("unavailable", "unresolved")  # why a game has no label


# ---------------------------------------------------------------- predictions

def blind_tables(tables: dict) -> dict:
    """The warehouse tables with every outcome after 2024 blanked, so none can reach a feature."""
    games = tables["games"].copy()
    games.loc[games["release_date"] > cfg.OUTCOME_CUTOFF, "reached_hit"] = np.nan
    return tables | {"games": games}


def blind_features(tables: dict, frozen: pd.DataFrame) -> pd.DataFrame:
    """Features of 2025 games. Stops unless the same run reproduces every frozen row exactly."""
    table = build(blind_tables(tables), cfg.PRELAUNCH_SPLITS | {cfg.BLIND_SPLIT: (cfg.BLIND_YEAR,) * 2})
    earlier = table[table["split"] != cfg.BLIND_SPLIT].reset_index(drop=True)
    inputs = ["appid", *cfg.PRELAUNCH_FEATURES]
    if len(earlier) != len(frozen) or not np.array_equal(earlier[inputs].to_numpy(), frozen[inputs].to_numpy()):
        raise SystemExit("the build does not reproduce the frozen features; steam.db or the code changed")
    rows = table[table["split"] == cfg.BLIND_SPLIT].reset_index(drop=True)
    return rows.drop(columns=OUTCOME_COLUMNS)


def predictions(rows: pd.DataFrame, calibrator: dict) -> pd.DataFrame:
    models = joblib.load(cfg.PRELAUNCH_MODEL_PATH)
    out = rows[["appid", "release_date", "dev_cluster"]].copy()
    out["no_studio_hit"] = ((rows["dev_prior_hits"] == 0) & (rows["pub_prior_hits"] == 0)).astype(int)
    for name in MODELS:
        out[f"p_{name}"] = predict(models[name], rows).round(8)
    out["p_calibrated"] = apply_calibrator(calibrator, out[f"p_{LOGREG}"]).round(8)
    return out


def rules() -> dict:
    """The numbers the scoring run will use, copied into the lock."""
    return {"hit_reviews": cfg.HIT_REVIEWS, "min_lift": cfg.BLIND_MIN_LIFT,
            "calibration_range": list(cfg.BLIND_CALIBRATION_RANGE),
            "max_unresolved": cfg.BLIND_MAX_UNRESOLVED,
            "unavailable_flag": cfg.BLIND_UNAVAILABLE_FLAG}


def run_predict() -> None:
    if cfg.BLIND_PREDICTIONS_PATH.exists() or cfg.BLIND_LOCK_PATH.exists():
        raise SystemExit("2025 predictions already exist; they are made once")
    require_committed(RULE_FILES)
    if not pilot_result()[0]:  # a failed pilot changes the rules, which predictions would lock
        raise SystemExit("run src.fetch_outcomes --pilot first and resolve any failed check")
    _, prelaunch = load_frozen()  # stops if the Session 4 models or features changed
    decision = json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))
    rows = blind_features(load_tables(), pd.read_parquet(cfg.PRELAUNCH_FEATURES_PATH))
    if len(rows) != cfg.BLIND_GAMES:
        raise SystemExit(f"{len(rows):,} games instead of the pre-registered {cfg.BLIND_GAMES:,}")
    rows.to_parquet(cfg.BLIND_FEATURES_PATH, index=False)
    cfg.BLIND_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(predictions(rows, decision["calibrator"]), cfg.BLIND_PREDICTIONS_PATH)
    lock = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rules_commit": git("rev-parse", "HEAD").stdout.strip(), "games": len(rows), "rules": rules(),
        "calibrator": decision["calibrator"], "tau_star": decision["tau_star"], "payoff": decision["payoff"],
        "train_hit_rate": prelaunch["train_hit_rate"],
        "preregistration_sha256": text_sha(cfg.PREREGISTRATION_PATH),
        "predictions_sha256": text_sha(cfg.BLIND_PREDICTIONS_PATH),
        "models_sha256": prelaunch["models_sha256"],
        "decision_settings_sha256": text_sha(cfg.DECISION_SETTINGS_PATH),
        "blind_features_sha256": hashlib.sha256(cfg.BLIND_FEATURES_PATH.read_bytes()).hexdigest(),
        "code_sha256": {n: text_sha(cfg.ROOT / n) for n in RULE_FILES if n.endswith(".py")},
    }
    cfg.BLIND_LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] {len(rows):,} predictions locked. Commit and push both files in outputs/blind_2025/ "
          "before any 2025 download.")


# ---------------------------------------------------------------- scoring

def model_metrics(frame: pd.DataFrame, weights: np.ndarray, train_rate: float) -> pd.DataFrame:
    """Ranking quality per model, and LightGBM's paired PR-AUC gain over the headline model."""
    y, rows, draws = frame["hit"].to_numpy(), [], {}
    for name in MODELS:
        p = frame[f"p_{name}"].to_numpy()
        resampled = weighted_metrics(y, p, weights)
        draws[name] = resampled["pr_auc"]
        row = {"model": name, "headline": int(name == LOGREG), **score(y, p, train_rate)}
        for label, values in resampled.items():
            row[f"{label}_low"], row[f"{label}_high"] = interval(values)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["pr_auc_gain_low"], table["pr_auc_gain_high"] = 0.0, 0.0
    table.loc[table["model"] == LGBM, ["pr_auc_gain_low", "pr_auc_gain_high"]] = interval(draws[LGBM] - draws[LOGREG])
    return table


def subset_row(name: str, frame: pd.DataFrame, lock: dict, label: str = "hit") -> dict:
    y, p = frame[label].to_numpy(), frame["p_calibrated"].to_numpy()
    signed = p >= lock["tau_star"]
    hits, caught = int(y.sum()), int(y[signed].sum())
    row = {"subset": name, "games": len(y), "hits": hits, "hit_rate": y.mean() if len(y) else np.nan,
           "mean_predicted": p.mean() if len(y) else np.nan, "signed": int(signed.sum()), "hits_signed": caught,
           "net_payoff_usd": lock["payoff"]["gain_hit_usd"] * caught
           - lock["payoff"]["loss_flop_usd"] * (int(signed.sum()) - caught)}
    enough = hits >= MIN_HITS and hits < len(y)
    full = score(y, p, lock["train_hit_rate"]) if enough else {}
    return row | {k: full.get(k, np.nan) for k in ("pr_auc", "roc_auc", "top_decile_lift")}


def pass_marks(metrics: pd.DataFrame, calibration: pd.DataFrame, table: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """The pre-registered criteria. All rows are published, passed or not."""
    lift = metrics.set_index("model").loc[LOGREG, "top_decile_lift"]
    shifted = calibration.set_index("method").loc["calibrated"]
    ratio = shifted["mean_predicted"] / shifted["hit_rate"]
    low, high = rule["calibration_range"]
    by_policy = table.set_index("policy")
    payoff = by_policy.loc["calibrated, tau*", "net_payoff_low"]
    advantage = by_policy.loc["top 10% of scores", "tau_star_advantage_low"]
    rows = [("ranking", "top-10% lift", lift, f">= {rule['min_lift']:g}", lift >= rule["min_lift"]),
            ("calibration", "mean prediction / hit rate", ratio, f"{low:g} to {high:g}", low <= ratio <= high),
            ("signing", "net payoff, lower 95% bound (USD)", payoff, "> 0", payoff > 0),
            ("signing", "advantage over signing the top 10%, lower 95% bound (USD)", advantage, "> 0", advantage > 0)]
    return pd.DataFrame(rows, columns=["claim", "measure", "value", "pass_mark", "passed"]).astype({"passed": int})


def left_out_table(frame: pd.DataFrame, left_out: pd.DataFrame, lock: dict) -> pd.DataFrame:
    """How many games have no label, and how the model scored them next to the games that do."""
    everything = pd.concat([frame, left_out], ignore_index=True)
    everything["top"] = top_share(everything[f"p_{LOGREG}"].to_numpy())
    reason = everything["reason"].fillna("scored") if "reason" in everything else pd.Series("scored", everything.index)
    rows = []
    for name in ("scored", *REASONS):
        part = everything[reason == name]
        p = part["p_calibrated"]
        rows.append({"games_are": name, "games": len(part), "share": len(part) / len(everything),
                     "mean_predicted": p.mean(), "median_predicted": p.median(), "p90_predicted": p.quantile(0.9),
                     "max_predicted": p.max(), "expected_hits": p.sum(), "in_top_10pct": int(part["top"].sum()),
                     "signed_at_tau_star": int((p >= lock["tau_star"]).sum())})
    return pd.DataFrame(rows)


def left_out_bounds(frame: pd.DataFrame, left_out: pd.DataFrame, lock: dict) -> pd.DataFrame:
    """The pass marks over all games, for the worst and best outcomes the left-out games could have had.

    Four cases hold the extremes of every measure: none of them is a hit, all are, or only those
    inside or outside the top 10% of scores. The last two matter for the lift, and for the advantage
    over signing the top 10%, which a hit can move either way.
    """
    everything = pd.concat([frame, left_out], ignore_index=True)
    p_raw, p_cal = everything[f"p_{LOGREG}"].to_numpy(), everything["p_calibrated"].to_numpy()
    weights, top, payoff = cluster_weights(everything["dev_cluster"]), top_share(p_raw), lock["payoff"]
    cases = {"none": np.zeros(len(top), bool), "all": np.ones(len(top), bool), "top": top, "rest": ~top}
    tables = []
    for hits in cases.values() if len(left_out) else [cases["none"]]:
        y = np.where(np.arange(len(top)) < len(frame), everything["hit"], hits).astype(int)
        metrics = pd.DataFrame([{"model": LOGREG, **score(y, p_raw, lock["train_hit_rate"])}])
        calibration = pd.DataFrame([{"method": "calibrated", "mean_predicted": p_cal.mean(), "hit_rate": y.mean()}])
        signed = policy_table(y, policies(p_raw, p_cal, lock["tau_star"]), weights, payoff["gain_hit_usd"],
                              payoff["loss_flop_usd"], cfg.BLIND_SPLIT)
        tables.append(pass_marks(metrics, calibration, signed, lock["rules"]))
    out = tables[0][["claim", "measure", "pass_mark"]].copy()
    values = np.array([t["value"] for t in tables], float)
    return out.assign(lowest=values.min(0), highest=values.max(0),
                      passes_in_every_case=np.min([t["passed"] for t in tables], axis=0))


def results(frame: pd.DataFrame, lock: dict, left_out: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Every table of the test, from predictions and outcomes alone.

    `frame`: the predictions plus `hit`. Other `hit_*` columns are scored as alternative labels.
    `left_out`: the predictions of games without a label, plus the `reason`. They enter only the
    left_out tables, never the metrics or the pass marks.
    """
    if left_out is None:
        left_out = frame.head(0).assign(reason=pd.Series(dtype=object))
    y, weights = frame["hit"].to_numpy(), cluster_weights(frame["dev_cluster"])
    p_raw, p_cal = frame[f"p_{LOGREG}"].to_numpy(), frame["p_calibrated"].to_numpy()
    payoff, split = lock["payoff"], cfg.BLIND_SPLIT
    scores = {"raw": p_raw, "calibrated": p_cal}
    metrics = model_metrics(frame, weights, lock["train_hit_rate"])
    calibration = calibration_table(y, scores, weights, lock["train_hit_rate"], split, "raw")
    signed = policy_table(y, policies(p_raw, p_cal, lock["tau_star"]), weights, payoff["gain_hit_usd"],
                          payoff["loss_flop_usd"], split)
    none = frame["no_studio_hit"] == 1
    segments = [subset_row("all games", frame, lock), subset_row("no studio hit on record", frame[none], lock),
                subset_row("a studio hit on record", frame[~none], lock)]
    labels = [subset_row(c, frame[frame[c].notna()], lock, c) for c in frame if c == "hit" or c.startswith("hit_")]
    return {"metrics": metrics, "calibration": calibration, "reliability": reliability(y, scores, split),
            "policies": signed, "sensitivity": sensitivity(y, p_raw, p_cal, payoff, split),
            "segments": pd.DataFrame(segments), "labels": pd.DataFrame(labels).rename(columns={"subset": "label"}),
            "pass_marks": pass_marks(metrics, calibration, signed, lock["rules"]),
            "scored_games": frame[["appid", "hit", "p_calibrated"]].astype({"hit": int}),
            "left_out": left_out_table(frame, left_out, lock),
            "left_out_games": left_out[["appid", "reason", "p_calibrated"]],
            "left_out_bounds": left_out_bounds(frame, left_out, lock)}


def join_outcomes(table: pd.DataFrame, con) -> pd.DataFrame:
    """Predictions with the primary label and the pre-registered alternatives.

    A missing label is NaN, and `reason` says why: "unavailable" or "unresolved".
    """
    out = outcomes(con, table, GROUPS[str(cfg.BLIND_YEAR)])
    total = out[f"n_{TOTAL}"]
    renamed = {f"hit_{TOTAL}": "hit", f"hit_{TOTAL_STEAM}": "hit_steam_purchases",
               f"hit_{FIRST_LONG}": "hit_first_365_days", f"hit_{FIRST_SHORT}": "hit_first_90_days"}
    out = out.rename(columns=renamed)
    for reviews in cfg.TARGET_SENSITIVITY_REVIEWS:
        out[f"hit_{reviews}_reviews"] = (total >= reviews).astype(float).where(total.notna())
    out["reason"] = np.select([out["hit"].notna(), out["unavailable"]], [None, "unavailable"], "unresolved")
    return out[[*table.columns, *renamed.values(), *(f"hit_{r}_reviews" for r in cfg.TARGET_SENSITIVITY_REVIEWS),
                "reason"]]


def write_results(tables: dict, folder: Path) -> None:
    """Written once: the folder may not hold any earlier result."""
    if any((folder / f"{name}.csv").exists() for name in RESULTS):
        raise SystemExit("2025 results already exist: the test is scored once")
    for name in RESULTS:
        write_csv(tables[name].round(6), folder / f"{name}.csv")


def run_score() -> None:
    lock = require_blind_record()
    if any((cfg.BLIND_DIR / f"{name}.csv").exists() for name in RESULTS):
        raise SystemExit("2025 results already exist: the test is scored once")
    if not cfg.OUTCOMES_DB_PATH.exists():
        raise SystemExit("no outcomes yet: run src.fetch_outcomes --group 2025")
    table = pd.read_csv(cfg.BLIND_PREDICTIONS_PATH)
    con = sqlite3.connect(f"{cfg.OUTCOMES_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        frame = join_outcomes(table, con)
        ids = set(table["appid"])
        fetched = [t for a, t in con.execute("SELECT appid, fetched_at FROM fetch_log UNION ALL "
                                             "SELECT appid, asked_at FROM empty_answers") if a in ids]
    finally:
        con.close()
    committed = committed_at(name_of(cfg.BLIND_PREDICTIONS_PATH))
    if fetched and min(map(datetime.fromisoformat, fetched)) < committed:
        raise SystemExit("some 2025 outcomes were fetched before the predictions were committed")
    missing, unresolved = frame["hit"].isna(), frame["reason"] == "unresolved"
    if unresolved.mean() > lock["rules"]["max_unresolved"]:
        raise SystemExit(f"{unresolved.sum():,} games are unresolved, above the "
                         f"{lock['rules']['max_unresolved']:.1%} limit: finish the download first")
    gone = frame["reason"] == "unavailable"
    write_results(results(frame[~missing].drop(columns="reason").reset_index(drop=True), lock,
                          frame[missing].reset_index(drop=True)), cfg.BLIND_DIR)
    changed = [n for n, value in lock["code_sha256"].items() if text_sha(cfg.ROOT / n) != value]
    run = {"scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "commit": git("rev-parse", "HEAD").stdout.strip(), "games_scored": int((~missing).sum()),
           "games_unresolved": int(unresolved.sum()), "games_unavailable": int(gone.sum()),
           "bounds_required_next_to_claims": bool(gone.mean() > lock["rules"]["unavailable_flag"]),
           "code_changed_since_lock": changed}
    (cfg.BLIND_DIR / "scoring_run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    for name in ("pass_marks", "left_out", "left_out_bounds"):
        print(pd.read_csv(cfg.BLIND_DIR / f"{name}.csv").to_string(index=False))
    if run["bounds_required_next_to_claims"]:
        print(f"More than {lock['rules']['unavailable_flag']:.0%} of the games are unavailable: publish the bounds "
              "next to every claim.")
    if changed:
        print("Code changed since the predictions were locked; explain it in NOTES.md: " + ", ".join(changed))


# ---------------------------------------------------------------- rehearsal

def run_rehearsal() -> None:
    """Push 2024, scored long ago, through this module; it must give the published results."""
    _, prelaunch = load_frozen()
    decision = json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))
    frozen = pd.read_parquet(cfg.PRELAUNCH_FEATURES_PATH)
    rows = blind_features(load_tables(), frozen)
    leaked = [c for c in OUTCOME_COLUMNS if c in rows]
    print(f"2025 inputs: {len(rows):,} games, outcome columns: {leaked or 'none'}; not predicted here")
    frame = frozen[frozen["split"] == "test"].reset_index(drop=True)
    table = predictions(frame, decision["calibrator"]).assign(hit=frame["reached_hit"].astype(int))
    lock = {**{k: decision[k] for k in ("calibrator", "tau_star", "payoff")}, "rules": rules(),
            "train_hit_rate": prelaunch["train_hit_rate"]}
    tables = results(table, lock)

    def published(name, index):
        return pd.read_csv(cfg.APP_DATA_DIR / f"{name}.csv").set_index(index)

    metrics, old = tables["metrics"].set_index("model"), published("prelaunch_test_metrics", "model")
    gaps = {f"{m}.{c}": abs(metrics.loc[m, c] - old.loc[m, c]) for m in MODELS
            for c in ("pr_auc", "pr_auc_low", "pr_auc_high", "roc_auc", "brier", "log_loss", "top_decile_lift")}
    policy, old = tables["policies"].set_index("policy"), published("decision_test_policies", "policy")
    money = (policy["net_payoff_usd"] - old["net_payoff_usd"]).abs().max()
    signed = (policy["signed"] - old["signed"]).abs().max()
    cal, old = tables["calibration"].set_index("method"), published("decision_test_calibration", "method")
    gaps["calibrated.log_loss"] = abs(cal.loc["calibrated", "log_loss"] - old.loc["intercept_shift", "log_loss"])
    if max(gaps.values()) > 1e-4 or signed or money > 1:
        raise SystemExit(f"2024 was not reproduced: {max(gaps, key=gaps.get)}, {signed} signed, ${money:,.2f}")
    with tempfile.TemporaryDirectory() as folder:
        write_results(tables, Path(folder))
        try:
            write_results(tables, Path(folder))
        except SystemExit:
            print("a second scoring run is refused")
        else:
            raise SystemExit("a second scoring run was not refused")
    print("\nPre-registered pass marks, applied to 2024 (already known):")
    print(tables["pass_marks"].to_string(index=False))
    print(f"[OK] 2024 reproduced: largest metric gap {max(gaps.values()):.1e}, {len(policy)} policies match")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--rehearse", action="store_true", help="run 2024 through the same code")
    action.add_argument("--predict", action="store_true", help="lock the 2025 predictions, once")
    action.add_argument("--score", action="store_true", help="compare them with the outcomes, once")
    args = parser.parse_args()
    if args.rehearse:
        run_rehearsal()
    elif args.predict:
        run_predict()
    else:
        run_score()


if __name__ == "__main__":
    main()

"""Sanity checks for calibration, tau*, payoffs and explanations. Fails loudly.

Usage (from the project root, after src.explain_prelaunch):
    .venv/Scripts/python.exe -m src.check_decision

Reads Train and 2023 only. Writes outputs/app_data/decision_checks.csv as the record of the run.
"""

import json
import sqlite3
import statistics
import subprocess
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src import config as cfg
from src.build_warehouse import Audit
from src.calibrate_decide import (TARGET, TEST_OUTPUTS, cross_fit, fit_calibrator, folds, load_frozen,
                                  run_final_test, sha)
from src.decision import apply_calibrator, linear_contributions
from src.retention_features import print_audit, write_csv
from src.train_prelaunch import FEATURES, linear_shap, load, predict


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(cfg.APP_DATA_DIR / f"decision_{name}.csv")


def check_calibration(audit, frame, y, p_raw, lock, train_rate) -> np.ndarray:
    parts, method = folds(frame), lock["calibrator"]["method"]
    shared = sum(len(set(frame["dev_cluster"].iloc[a]) & set(frame["dev_cluster"].iloc[b]))
                 for a, b in parts)
    audit.check("calibration", "developers_in_both_fold_sides", shared == 0, shared)
    scored = np.sort(np.concatenate([b for _, b in parts]))
    audit.check("calibration", "each_game_scored_once", np.array_equal(scored, np.arange(len(y))), len(scored))

    flipped = y.copy()  # a held-out game's own outcome must not reach its calibrated score
    flipped[parts[0][1]] = 1 - flipped[parts[0][1]]
    p_cal = cross_fit(method, p_raw, y, parts, train_rate)
    moved = np.abs(cross_fit(method, p_raw, flipped, parts, train_rate) - p_cal)
    audit.check("calibration", "own_fold_outcomes_leak", moved[parts[0][1]].max() == 0, moved[parts[0][1]].max())
    audit.check("calibration", "control_other_folds_move", moved[parts[1][1]].max() > 0, moved[parts[1][1]].max())

    again = fit_calibrator(method, p_raw, y, train_rate)
    gap = max(abs(again[k] - lock["calibrator"][k]) for k in ("intercept", "slope"))
    audit.check("calibration", "locked_calibrator_reproduced", gap < 1e-9, gap, method)
    final = apply_calibrator(lock["calibrator"], p_raw)
    audit.check("calibration", "mean_matches_2023_hit_rate", abs(final.mean() - y.mean()) < 1e-6,
                final.mean() - y.mean())
    order = np.argsort(p_raw, kind="stable")
    audit.check("calibration", "ranking_unchanged", (np.diff(final[order]) >= 0).all(), 1)
    saved = table("calibration").set_index("method").loc[method]
    gap = abs(np.mean((y - p_cal) ** 2) - saved["brier"])
    audit.check("calibration", "saved_brier_reproduced", gap < 1e-5, gap)
    return p_cal


def check_payoffs(audit, y, p_raw, p_cal, lock) -> None:
    """Recompute the money with plain loops and SQL, sharing no code with the pipeline."""
    payoff, tau = lock["payoff"], lock["tau_star"]
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT COALESCE(m.total_reviews, m.recommendations), g.list_price_est FROM v_paid_games g "
            "JOIN app_metrics m USING (appid) WHERE g.release_year BETWEEN 2015 AND 2021 "
            "AND m.reached_hit = 1 AND g.list_price_est < 100").fetchall()
    finally:
        con.close()
    median = statistics.median(r * 30 * price for r, price in rows)
    gap = abs(median / payoff["median_hit_gross_proxy_usd"] - 1)
    audit.check("payoff", "anchor_vs_sql_relative_gap", gap < 0.02, gap,
                f"SQL drops placeholder prices: ${median:,.0f}")
    gain = payoff["median_hit_gross_proxy_usd"] * 0.7 * 0.6 * 0.5 - 50_000
    audit.check("payoff", "hit_gain_recomputed", abs(gain - payoff["gain_hit_usd"]) < 0.01, gain)
    audit.check("payoff", "flop_recoup_is_zero", payoff["loss_flop_usd"] == cfg.DEAL_STAKE_USD,
                payoff["flop_recoup_usd"])

    saved, gaps = table("policies").set_index("policy")["net_payoff_usd"], []
    for name, p, threshold in (("calibrated, tau*", p_cal, tau), ("raw, tau*", p_raw, tau),
                               ("calibrated, 0.50", p_cal, 0.5), ("raw, 0.50", p_raw, 0.5)):
        total = 0.0
        for hit, value in zip(y.tolist(), p.tolist()):
            if value >= threshold:
                total += gain if hit else -50_000
        gaps.append(abs(total - saved[name]))
    audit.check("payoff", "policy_payoffs_recomputed", max(gaps) < 1, max(gaps), "largest gap, $")
    audit.check("payoff", "sign_none_is_zero", saved["sign none"] == 0, saved["sign none"])

    # If the probabilities were exactly right, the best threshold must be break-even.
    grid = np.arange(0.01, 1, 0.001)
    expected = [np.where(p_cal >= t, p_cal * gain - (1 - p_cal) * 50_000, 0).sum() for t in grid]
    at_tau = np.where(p_cal >= tau, p_cal * gain - (1 - p_cal) * 50_000, 0).sum()
    audit.check("payoff", "tau_maximises_expected_payoff", at_tau >= max(expected) - 1e-6,
                grid[int(np.argmax(expected))], f"tau* = {tau:.4f}")
    ratios = table("sensitivity")
    audit.check("payoff", "tau_falls_as_gain_rises", (np.diff(ratios["break_even_tau"]) < 0).all(), len(ratios))
    columns = [c for c in ratios if c.endswith("_stakes") and not c.startswith("best")]
    over = float((ratios[columns].sub(ratios["best_in_hindsight_stakes"], axis=0)).filter(
        regex="^(net|cal|used)").max().max())
    audit.check("payoff", "nothing_beats_hindsight", over < 1e-6, over)
    base = ratios[ratios["is_base_case"] == 1].iloc[0]
    gap = abs(base["net_payoff_stakes"] * 50_000 - saved["calibrated, tau*"])
    audit.check("payoff", "base_ratio_matches_policy_table", gap < 1, gap)


def check_explanations(audit, model, frame, train, p_raw, lock) -> None:
    artifact = joblib.load(cfg.DECISION_ARTIFACT_PATH)
    values, base = linear_contributions(model, artifact["shap_centre"], frame, artifact["calibrator"])
    p_final = apply_calibrator(lock["calibrator"], p_raw)
    gap = np.abs(expit(values.sum(axis=1) + base) - p_final).max()
    audit.check("shap", "adds_up_to_calibrated_probability", gap < 1e-9, gap)
    reference, _ = linear_shap(model, frame, train)
    gap = np.abs(values[FEATURES].to_numpy() - reference * lock["calibrator"]["slope"]).max()
    audit.check("shap", "matches_session_4_linear_shap", gap < 1e-9, gap)

    cases, long = table("cases"), table("case_shap")
    audit.check("cases", "all_from_2023", set(cases["appid"]) <= set(frame["appid"]), len(cases))
    total = long.groupby(["case_type", "appid"])["shap_log_odds"].sum()
    keys = pd.MultiIndex.from_frame(cases[["case_type", "appid"]])
    gap = np.abs(total.loc[keys].to_numpy() + cases["base_log_odds"] - logit(cases["p_calibrated"])).max()
    audit.check("cases", "case_shap_adds_up", gap < 1e-3, gap, "saved to 6 decimals")
    tau = lock["tau_star"]
    signed, hit = cases["p_calibrated"] >= tau, cases["reached_hit"] == 1
    kind = cases["case_type"]
    wrong = int((~(signed & hit))[kind == "hit_signed"].sum() + (signed | ~hit)[kind == "hit_missed"].sum()
                + (~signed | hit)[kind == "false_alarm"].sum())
    audit.check("cases", "labels_match_outcomes", wrong == 0, wrong)


def refused(call) -> bool:
    try:
        call()
    except SystemExit:
        return True
    return False


def check_test_lock(audit, y, p_raw, lock) -> None:
    done = [n for n in TEST_OUTPUTS if (cfg.APP_DATA_DIR / f"{n}.csv").exists()]
    audit.info("test_set", "final_test_files_present", len(done), f"of {len(TEST_OUTPUTS)}")
    leaked = [p.name for p in cfg.APP_DATA_DIR.glob("decision_*.csv")
              if not p.name.startswith("decision_test_") and "test" in set(pd.read_csv(p).get("split", []))]
    audit.check("test_set", "validation_files_with_2024_rows", not leaked, len(leaked))
    with tempfile.TemporaryDirectory() as name:  # rehearsal on 2023: same code path, no 2024
        folder = Path(name)
        audit.check("test_set", "refused_without_lock",
                    refused(lambda: run_final_test("val_b", folder, folder / "none.json")), 1)
        tampered = folder / "tampered.json"
        tampered.write_text(json.dumps(lock | {"decision_artifact_sha256": "0"}), encoding="utf-8")
        audit.check("test_set", "refused_with_changed_hash",
                    refused(lambda: run_final_test("val_b", folder, tampered)), 1)
        rehearsal = run_final_test("val_b", folder).set_index("policy")
        signed = apply_calibrator(lock["calibrator"], p_raw) >= lock["tau_star"]
        expected = (lock["payoff"]["gain_hit_usd"] * y[signed].sum()
                    - lock["payoff"]["loss_flop_usd"] * (1 - y[signed]).sum())
        gap = abs(rehearsal.loc["calibrated, tau*", "net_payoff_usd"] - expected)
        audit.check("test_set", "rehearsal_payoff_gap", gap < 1, gap, "2023 data, 2024 unread")
        audit.check("test_set", "rehearsal_files_written",
                    all((folder / f"{n}.csv").exists() for n in TEST_OUTPUTS), len(TEST_OUTPUTS))
        size = (folder / "test_predictions.csv").stat().st_size * 14_655 / len(y)
        audit.check("test_set", "second_run_refused", refused(lambda: run_final_test("val_b", folder)), 1)
    current = sum(p.stat().st_size for p in cfg.APP_DATA_DIR.iterdir())
    projected = current + (0 if done else size)
    audit.check("artifacts", "app_data_bytes_with_test", projected < cfg.MAX_APP_DATA_BYTES, projected,
                "limit 1 MB, test predictions included")
    total = sum(p.stat().st_size for p in (cfg.ROOT / "outputs").rglob("*") if p.is_file())
    audit.check("artifacts", "outputs_bytes", total < cfg.MAX_OUTPUTS_BYTES, total, "limit 5 MB")


def main() -> None:
    audit = Audit()
    model, prelaunch = load_frozen()  # stops if the Session 4 models or features changed
    path = cfg.PRELAUNCH_MODEL_PATH.relative_to(cfg.ROOT).as_posix()
    same = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path], cwd=cfg.ROOT).returncode == 0
    audit.check("artifacts", "session_4_model_matches_git", same, same)
    lock = json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))
    audit.check("artifacts", "lock_matches_artifact",
                lock["decision_artifact_sha256"] == sha(cfg.DECISION_ARTIFACT_PATH), 1)
    data = load(("train", "val_b"))
    frame = data["val_b"]
    y, p_raw = frame[TARGET].to_numpy(), predict(model, frame)
    p_cal = check_calibration(audit, frame, y, p_raw, lock, prelaunch["train_hit_rate"])
    check_payoffs(audit, y, p_raw, p_cal, lock)
    check_explanations(audit, model, frame, data["train"], p_raw, lock)
    check_test_lock(audit, y, p_raw, lock)
    record = pd.DataFrame(audit.rows, columns=["section", "check", "value", "status", "note"])
    write_csv(record.round(6), cfg.APP_DATA_DIR / "decision_checks.csv")
    print_audit(audit)
    print(f"[OK] {(record['status'] == 'pass').sum()} checks passed")


if __name__ == "__main__":
    main()

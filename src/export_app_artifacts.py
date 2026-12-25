"""Export the two small artifacts that let the app run without LightGBM or per-game source data.

Usage (from the project root, after src.calibrate_decide):
    .venv/Scripts/python.exe -m src.export_app_artifacts

Nothing is fitted or chosen: the frozen model is saved on its own, and the 2023 cross-fitted
calibrated probabilities behind the published policy table are written out. 2024 is not loaded.
"""

import json

import joblib
import numpy as np
import pandas as pd

from src import config as cfg
from src.build_warehouse import Audit
from src.calibrate_decide import TARGET, cross_fit, folds, load_frozen
from src.decision import game_payoffs
from src.retention_features import print_audit, write_csv
from src.train_prelaunch import load, predict


def main() -> None:
    model, prelaunch = load_frozen()
    lock = json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))
    frame = load(("val_b",))["val_b"]
    y, p_raw = frame[TARGET].to_numpy(), predict(model, frame)
    p_cal = cross_fit(lock["calibrator"]["method"], p_raw, y, folds(frame), prelaunch["train_hit_rate"])

    joblib.dump(model, cfg.APP_MODEL_PATH, compress=3)
    table = pd.DataFrame({"hit": y, "p_calibrated": p_cal.round(6)})
    write_csv(table, cfg.VALIDATION_PREDICTIONS_CSV)

    audit, saved = Audit(), pd.read_csv(cfg.VALIDATION_PREDICTIONS_CSV)
    gap = np.abs(predict(joblib.load(cfg.APP_MODEL_PATH), frame) - p_raw).max()
    audit.check("app_model", "prediction_gap", gap == 0, gap, "against the frozen Session 4 model")
    audit.check("validation", "rows", len(saved) == len(frame), len(saved))
    audit.check("validation", "nulls", not saved.isna().any().any(), saved.isna().sum().sum())
    signed = saved["p_calibrated"] >= lock["tau_star"]
    policy = pd.read_csv(cfg.APP_DATA_DIR / "decision_policies.csv").set_index("policy").loc["calibrated, tau*"]
    audit.check("validation", "signed_matches_policy_table", signed.sum() == policy["signed"], signed.sum())
    payoff = game_payoffs(saved["hit"], signed, lock["payoff"]["gain_hit_usd"], lock["payoff"]["loss_flop_usd"])
    gap = abs(payoff.sum() - policy["net_payoff_usd"])
    audit.check("validation", "payoff_gap_usd", gap < 1, gap)
    print_audit(audit)
    print(f"[OK] {cfg.APP_MODEL_PATH.name}: {cfg.APP_MODEL_PATH.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

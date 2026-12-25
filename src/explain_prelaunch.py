"""Explain the locked decision: SHAP by feature group, and local 2023 case studies.

Usage (from the project root, after src.calibrate_decide):
    .venv/Scripts/python.exe -m src.explain_prelaunch

The headline logistic regression gets exact linear SHAP values. LightGBM's TreeExplainer is a
global comparison only. All values are associations in the model, not causes. 2024 is not loaded.
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.calibrate_decide import load_frozen
from src.cluster_archetypes import BLUE, GRAY, INK, MUTED, PLOT_STYLE, save_figure
from src.decision import apply_calibrator, linear_contributions
from src.retention_features import write_csv
from src.train_prelaunch import FEATURES, LABELS, LGBM, LOGREG, load, predict, tree_shap

ORANGE = "#d9601a"
GROUPS = cfg.PRELAUNCH_FEATURE_GROUPS
CASE_TYPES = {"hit_signed": "Hit, signed", "hit_missed": "Hit, passed on",
              "false_alarm": "Flop, signed", "near_threshold": "Closest to tau*"}


def by_group(values: pd.DataFrame) -> pd.DataFrame:
    """Sum SHAP inside each group first, so overlapping inputs can cancel out."""
    return pd.DataFrame({g: values[list(fs)].sum(axis=1) for g, fs in GROUPS.items()})


def group_table(contributions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, values in contributions.items():
        size = by_group(values).abs().mean()
        rows += [{"model": name, "group": g, "mean_abs_shap": v, "share": v / size.sum()}
                 for g, v in size.items()]
    return pd.DataFrame(rows).sort_values(["model", "mean_abs_shap"], ascending=[True, False])


def pick_cases(frame: pd.DataFrame, tau: float) -> pd.DataFrame:
    """Fixed rules, no hand-picking. Ties are broken by appid."""
    n, hit, signed = cfg.CASES_PER_TYPE, frame["reached_hit"] == 1, frame["p_calibrated"] >= tau
    frame = frame.sort_values("appid")
    hit, signed = hit.loc[frame.index], signed.loc[frame.index]
    picks = {
        "hit_signed": frame[hit & signed].nlargest(n, "reviews_all_games"),
        "hit_missed": frame[hit & ~signed].nlargest(n, "reviews_all_games"),
        "false_alarm": frame[~hit & signed].nlargest(n, "p_calibrated"),
        "near_threshold": frame.loc[(frame["p_calibrated"] - tau).abs().nsmallest(n).index]}
    return pd.concat([rows.assign(case_type=kind) for kind, rows in picks.items()])


def case_tables(cases: pd.DataFrame, values: pd.DataFrame, base: float, payoff: dict, tau: float):
    signed = cases["p_calibrated"] >= tau
    hit = cases["reached_hit"] == 1
    outcome = np.where(~signed, 0, np.where(hit, payoff["gain_hit_usd"], -payoff["loss_flop_usd"]))
    summary = cases[["case_type", "appid", "name", "release_date", "list_price", "dev_prior_games",
                     "dev_prior_hits", "pub_prior_games", "pub_prior_hits", "reviews_all_games",
                     "reached_hit", "p_raw", "p_calibrated"]].assign(
        signed=signed.astype(int), payoff_proxy_usd=outcome, base_log_odds=base)
    long = []
    for index, case in cases.iterrows():
        for group, features in GROUPS.items():
            long += [{"case_type": case["case_type"], "appid": case["appid"], "group": group,
                      "feature": f, "value": case[f], "shap_log_odds": values.at[index, f]}
                     for f in features]
    return summary, pd.DataFrame(long)


def draw_groups(table: pd.DataFrame, folder) -> None:
    wide = table.pivot(index="group", columns="model", values="mean_abs_shap").sort_values(LOGREG)
    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    at = np.arange(len(wide))
    for name, shift, color in ((LOGREG, 0.2, BLUE), (LGBM, -0.2, GRAY)):
        role = "headline" if name == LOGREG else "comparison"
        ax.barh(at + shift, wide[name], height=0.36, color=color, label=f"{LABELS[name]} ({role})")
        for y, value in zip(at + shift, wide[name]):
            ax.annotate(f"{value:.2f}", (value, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
    ax.set_yticks(at, wide.index)
    ax.set(xlabel="mean |SHAP| per game, log-odds (summed inside each group)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("What moves the predictions, 2023 releases (associations, not causes)", x=0)
    save_figure(fig, folder, "decision_shap_groups")


def draw_cases(cases: pd.DataFrame, values: pd.DataFrame, tau: float, folder) -> None:
    first = cases.drop_duplicates("case_type")
    grouped = by_group(values).loc[first.index]
    order = list(grouped.abs().mean().sort_values().index)
    limit = grouped.abs().to_numpy().max() * 1.3
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), sharex=True, sharey=True, layout="constrained")
    for ax, (index, case) in zip(axes.flat, first.iterrows()):
        row = grouped.loc[index, order]
        ax.barh(order, row, height=0.6, color=np.where(row >= 0, BLUE, ORANGE))
        for y, value in enumerate(row):
            ax.annotate(f"{value:+.2f}", (value, y), xytext=(4 if value >= 0 else -4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK,
                        ha="left" if value >= 0 else "right")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(xlim=(-limit, limit))
        name = case["name"] if len(case["name"]) <= 42 else case["name"][:40] + "..."
        ax.set_title(f"{CASE_TYPES[case['case_type']]}: {name}\n"
                     f"probability {case['p_calibrated']:.0%}, {case['reviews_all_games']:,.0f} reviews")
        ax.grid(axis="y", visible=False)
    for ax in axes[1]:
        ax.set_xlabel("push on the log-odds against an average Train game")
    fig.suptitle(f"Four 2023 decisions explained (blue raises, orange lowers; sign at {tau:.1%} or more)",
                 x=0.01, ha="left")
    save_figure(fig, folder, "decision_local_cases")


def main() -> None:
    model, _ = load_frozen()
    artifact = joblib.load(cfg.DECISION_ARTIFACT_PATH)
    frame, tau = load(("val_b",))["val_b"], artifact["tau"]
    frame["p_raw"] = predict(model, frame)
    frame["p_calibrated"] = apply_calibrator(artifact["calibrator"], frame["p_raw"])
    values, base = linear_contributions(model, artifact["shap_centre"], frame, artifact["calibrator"])
    boosted, _ = tree_shap(joblib.load(cfg.PRELAUNCH_MODEL_PATH)[LGBM], frame)
    groups = group_table({LOGREG: values, LGBM: pd.DataFrame(boosted, columns=FEATURES)})
    cases = pick_cases(frame, tau)
    summary, long = case_tables(cases, values, base, artifact["payoff"], tau)
    for name, table in {"shap_groups": groups, "cases": summary, "case_shap": long}.items():
        write_csv(table.round(6), cfg.APP_DATA_DIR / f"decision_{name}.csv")
    plt.rcParams.update(PLOT_STYLE)
    draw_groups(groups, cfg.FIGURES_DIR)
    draw_cases(cases, values, tau, cfg.FIGURES_DIR)
    pd.set_option("display.width", 220)
    print(groups.round(3).to_string(index=False))
    print(summary.drop(columns=["base_log_odds", "release_date"]).round(3).to_string(index=False))
    print("[OK] 2023 only; 2024 was not loaded")


if __name__ == "__main__":
    main()

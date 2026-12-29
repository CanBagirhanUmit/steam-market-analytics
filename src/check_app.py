"""Smoke tests and number checks for the Streamlit app and the README. Fails loudly.

Usage (from the project root, after src.export_app_artifacts):
    .venv/Scripts/python.exe -m src.check_app
    .venv/Scripts/python.exe -m src.check_app --render-only   # pages only; needs requirements.txt alone

The full run repeats the page tests in a temporary copy without data/, where importing SHAP,
LightGBM, matplotlib or any pipeline module is an error. It writes nothing to the project.
"""

import argparse
import importlib.abc
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from streamlit.testing.v1 import AppTest

from src import config as cfg

PAGES = ("market", "sales", "prediction", "policy", "simulator")
APP_FILES = ("app.py", "views", "src", "outputs", ".streamlit")
BLOCKED = ("lightgbm", "shap", "matplotlib", "seaborn", "duckdb", "tqdm")
APP_MODULES = ("src.config", "src.decision", "src.check_app")


class Blocker(importlib.abc.MetaPathFinder):
    """Makes any import the deployed app must not need fail."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED or (name.startswith("src.") and name not in APP_MODULES):
            raise ImportError(f"the app must not import {name}")
        return None


def page(name: str) -> AppTest:
    return run(AppTest.from_string(f"from views import {name}\n{name}.render()", default_timeout=120))


def run(app: AppTest) -> AppTest:
    app.run()
    if app.exception:
        raise SystemExit("page failed: " + "; ".join(e.value for e in app.exception))
    return app


def metrics(app: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in app.metric}


def render_all() -> int:
    """Open every page and use every kind of control. Returns the number of page runs."""
    from views.market import TAG_VIEWS
    from views.sales import MODELS

    runs = 1
    if not run(AppTest.from_file(str(cfg.ROOT / "app.py"), default_timeout=120)).title:
        raise SystemExit("app.py rendered nothing")
    apps = {name: page(name) for name in PAGES}
    runs += len(PAGES)

    def step(name, widget, value):
        nonlocal runs
        widget.set_value(value)
        run(apps[name])
        runs += 1

    market, sales, policy = apps["market"], apps["sales"], apps["policy"]
    for genres in ([], ["RPG"]):
        step("market", market.multiselect[0], genres)
    for view in TAG_VIEWS:
        step("market", market.segmented_control(key="tag_view"), view)
    for model in MODELS:
        step("sales", sales.segmented_control(key="sales_model"), model)
    step("policy", policy.segmented_control(key="policy_year"), "2023 (Validation)")
    cases = pd.read_csv(cfg.APP_DATA_DIR / "decision_cases.csv")
    for kind, rows in cases.groupby("case_type"):
        step("policy", policy.segmented_control(key="case_type"), kind)
        for appid in rows["appid"]:
            step("policy", policy.selectbox(key=f"case_{kind}"), appid)

    simulator = apps["simulator"]
    for appid, expected in zip(cases["appid"], cases["p_calibrated"]):
        step("simulator", simulator.selectbox(key="sim_case"), appid)
        shown = metrics(simulator)["Calibrated chance of a hit"]
        if shown != f"{expected:.1%}":
            raise SystemExit(f"case {appid}: the simulator shows {shown}, not {expected:.1%}")
    step("simulator", simulator.selectbox(key="sim_case"), None)
    step("simulator", simulator.number_input(key="sim_dev_prior_hits"), 9)
    if not simulator.warning:
        raise SystemExit("more hits than games gave no warning")
    step("simulator", simulator.slider(key="sim_stake"), 300)
    if not simulator.error or metrics(simulator)["Net payoff proxy, 2024"] != "$0":
        raise SystemExit("a stake no hit can repay must sign nothing")
    for value in (100, 10):
        step("simulator", simulator.slider(key="sim_publisher"), value)
        step("simulator", simulator.slider(key="sim_owners"), 130 if value == 100 else 10)
    step("simulator", simulator.radio(key="sim_mode"), "Gain-to-loss ratio")
    for ratio in (0.25, 15.0):
        step("simulator", simulator.slider(key="sim_ratio"), ratio)
    return runs


def check_simulator(audit) -> None:
    import joblib
    from src.decision import apply_calibrator, break_even
    from views import simulator

    lock = json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))
    payoff, tau = lock["payoff"], lock["tau_star"]
    long = pd.read_csv(cfg.APP_DATA_DIR / "decision_case_shap.csv").drop_duplicates(["appid", "feature"])
    cases = pd.read_csv(cfg.APP_DATA_DIR / "decision_cases.csv").set_index("appid")
    p_gap, shap_gap = [], []
    for appid, rows in long.groupby("appid"):
        rows = rows.set_index("feature")
        p, values, _ = simulator.score(rows["value"].to_dict())
        p_gap.append(abs(p - cases.loc[appid, "p_calibrated"]))
        shap_gap.append((values - rows["shap_log_odds"]).abs().max())
    audit.check("simulator", "case_probability_gap", max(p_gap) < 1e-5, max(p_gap), f"{len(p_gap)} real games")
    audit.check("simulator", "case_shap_gap", max(shap_gap) < 1e-5, max(shap_gap))

    rng, gaps, sums = np.random.default_rng(cfg.RANDOM_SEED), [], []
    full = joblib.load(cfg.PRELAUNCH_MODEL_PATH)["logistic_regression"]
    for _ in range(200):  # arbitrary inputs, as a visitor might enter them
        row = {f: float(rng.integers(0, 2)) for f in cfg.PRELAUNCH_FEATURES}
        row |= {"list_price": rng.uniform(0.49, 99.99), "release_month": int(rng.integers(1, 13)),
                "release_weekday": int(rng.integers(0, 7))}
        for studio in ("dev", "pub"):
            games = int(rng.integers(0, 100))
            hits = int(rng.integers(0, games + 1))
            row |= {f"{studio}_prior_games": games, f"{studio}_prior_hits": hits,
                    f"{studio}_hit_rate_vs_market": simulator.rate_vs_market(games, hits, 0.08)}
        p, values, base = simulator.score(row)
        frame = pd.DataFrame([row])[list(cfg.PRELAUNCH_FEATURES)]
        gaps.append(abs(p - apply_calibrator(lock["calibrator"], full.predict_proba(frame)[:, 1])[0]))
        sums.append(abs(expit(base + values.sum()) - p))
    audit.check("simulator", "matches_frozen_model", max(gaps) < 1e-12, max(gaps), "200 random launches")
    audit.check("simulator", "shap_adds_up", max(sums) < 1e-9, max(sums))
    audit.check("simulator", "no_history_scores_1", abs(simulator.rate_vs_market(0, 0, 0.08) - 1) < 1e-12, 1)

    gain = simulator.deal_gain(payoff["stake_usd"], payoff["publisher_share"], payoff["realised_price_share"],
                               payoff["owners_per_review_assumption"])
    gap = abs(break_even(gain, payoff["loss_flop_usd"]) - tau)
    audit.check("payoff", "default_terms_give_tau", gap < 1e-12, gap, f"tau* = {tau:.4f}")
    for year, prefix in (("2023", "decision_"), ("2024", "decision_test_")):
        saved = pd.read_csv(cfg.APP_DATA_DIR / f"{prefix}policies.csv").set_index("policy").loc["calibrated, tau*"]
        past = simulator.replay(year, gain, payoff["loss_flop_usd"], tau)
        audit.check("payoff", f"signed_{year}", past["signed"] == saved["signed"], past["signed"])
        gap = abs(past["net"] - saved["net_payoff_usd"])
        audit.check("payoff", f"net_gap_{year}_usd", gap < 1, gap, f"${past['net']:,.0f}")
        ratios = pd.read_csv(cfg.APP_DATA_DIR / f"{prefix}sensitivity.csv")
        # Scores are stored rounded, so a game within half a digit of tau* may switch sides.
        scores = pd.read_csv(cfg.APP_DATA_DIR / f"{simulator.YEARS[year]}.csv")["p_calibrated"]
        half_digit = 5.01e-7 if year == "2023" else 5.01e-5
        gaps, excess = [], []
        for r, net in zip(ratios["gain_loss_ratio"], ratios["net_payoff_stakes"]):
            threshold = break_even(r, 1.0)
            borderline = int((scores - threshold).abs().le(half_digit).sum())
            gaps.append(abs(simulator.replay(year, r, 1.0, threshold)["net"] - net))
            excess.append(gaps[-1] - borderline * max(r, 1))
        audit.check("payoff", f"ratio_curve_gap_{year}_stakes", max(excess) < 0.01, max(gaps),
                    f"{len(ratios)} ratios; rounding only")


def check_equal_time(audit) -> None:
    """The equal-time tables hold 2015-2024 only and agree with each other and the published lifetime share."""
    data = pd.read_csv(cfg.APP_DATA_DIR / "equal_time_2015_2024.csv")
    summary = pd.read_csv(cfg.APP_DATA_DIR / "equal_time_summary.csv").set_index("measure")["value"]
    published = pd.read_csv(cfg.APP_DATA_DIR / "kpi_yearly_market.csv").set_index("release_year")["hit_share"]
    windows = {days: rows.set_index("release_year") for days, rows in data.groupby("window_days")}
    years = list(range(cfg.OUTCOME_SAMPLE_YEARS[0], cfg.BLIND_YEAR))
    complete = set(windows) == {cfg.OUTCOME_LONG_DAYS, cfg.OUTCOME_SHORT_DAYS} and all(
        list(t.index) == years for t in windows.values())
    audit.check("equal_time", "years_2015_to_2024_only", complete, data["release_year"].max())
    audit.check("equal_time", "unresolved_games", data["unresolved"].sum() == 0, data["unresolved"].sum())
    main = windows[cfg.OUTCOME_LONG_DAYS]
    audit.info("equal_time", "unavailable_games", main["unavailable"].sum(), f"of {main['sampled'].sum():,} sampled")
    ordered = data["low"].le(data["hit_share"]) & data["hit_share"].le(data["high"]) \
        & data["high"].le(data["high_if_missed"]) & data["if_unavailable_flops"].le(data["hit_share"]) \
        & data["hit_share"].le(data["if_unavailable_hits"])
    audit.check("equal_time", "bounds_out_of_order", ordered.all(), (~ordered).sum())
    gap = (main["lifetime_hit_share"] - published[years]).abs().max()
    audit.check("equal_time", "lifetime_gap_to_kpi", gap < 6e-5, gap)
    change = main.loc[years[-1]] - main.loc[years[0]]
    gap = max(abs(change["hit_share"] - summary["equal_time_change"]),
              abs(change["lifetime_hit_share"] - summary["lifetime_change"]))
    audit.check("equal_time", "summary_gap", gap < 3e-5, gap, "rounding only")


def check_readme(audit) -> None:
    text = (cfg.ROOT / "README.md").read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", text.replace("**", ""))

    def table(name, index):
        return pd.read_csv(cfg.APP_DATA_DIR / f"{name}.csv").set_index(index)

    test, cal = table("prelaunch_test_metrics", "model"), table("decision_test_calibration", "method")
    rules, years = table("decision_test_policies", "policy"), table("kpi_yearly_market", "release_year")
    studios = table("kpi_studio_track_record", ["role", "track_record"])["hit_share"]
    sales = pd.read_csv(cfg.APP_DATA_DIR / "calibration_metrics.csv").query(
        "scenario == 'primary' and validation == 'leave_one_out'").set_index("model")["mape"]
    bands = pd.read_csv(cfg.APP_DATA_DIR / "decision_test_reliability.csv")
    top = bands[(bands["method"] == "intercept_shift") & (bands["band_low"] == 0.7)].iloc[0]
    ablation = pd.read_csv(cfg.APP_DATA_DIR / "prelaunch_ablations.csv").query(
        "model == 'logistic_regression' and split == 'val_b'").set_index("scenario")["pr_auc"]
    cyber = table("cyberpunk_event_windows", ["event", "phase"])
    launch = cyber.loc["Launch", ["positive", "negative"]].sum()
    logit, best = test.loc["logistic_regression"], rules.loc["calibrated, tau*"]
    lock = json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))
    indie = table("indie_ood", ["game_label", "units_scope"])
    whole = indie.xs("total", level="units_scope")
    ratio = whole["predicted_ridge"] / whole["official_units_millions"]
    pc = [indie.loc[key, "units_per_review_steam"] for key in (
        ("Inscryption", "total"), ("Stardew Valley", "pc_subset"), ("Hollow Knight (2017)", "pc_subset"))]
    equal = pd.read_csv(cfg.APP_DATA_DIR / "equal_time_2015_2024.csv").query(
        "window_days == @cfg.OUTCOME_LONG_DAYS").set_index("release_year")
    fall = table("equal_time_summary", "measure")
    claims = [
        f"({logit['n']:,.0f} games, {logit['hit_rate']:.1%} hits)",
        f"PR-AUC {logit['pr_auc']:.3f} against {test.loc['dummy', 'pr_auc']:.3f} by chance",
        f"ROC-AUC {logit['roc_auc']:.3f}", f"PR-AUC {test.loc['lightgbm', 'pr_auc']:.3f}",
        f"holds {logit['top_decile_recall']:.0%} of all hits, a {logit['top_decile_lift']:.1f}x lift",
        f"from {cal.loc['raw', 'log_loss']:.3f} to {cal.loc['intercept_shift', 'log_loss']:.3f}",
        f"${best['net_payoff_usd'] / 1e6:.1f}M (95% interval {best['net_payoff_low'] / 1e6:.1f} to "
        f"{best['net_payoff_high'] / 1e6:.1f})",
        f"-${-rules.loc['sign all', 'net_payoff_usd'] / 1e6:.1f}M",
        f"${rules.loc['raw, 0.50', 'net_payoff_usd'] / 1e6:.1f}M",
        f"average {top['mean_predicted']:.0%} predicted, but {top['hit_rate']:.0%} become hits",
        f"from {years.loc[2015, 'paid_releases']:,} in 2015 to {years.loc[2024, 'paid_releases']:,} in 2024",
        f"from {years.loc[2015, 'hit_share']:.1%} to {years.loc[2024, 'hit_share']:.1%}",
        f"from {equal.loc[2015, 'hit_share']:.1%} to {equal.loc[2024, 'hit_share']:.1%}",
        f"{-fall.loc['equal_time_change', 'value'] * 100:.1f} points instead of "
        f"{-fall.loc['lifetime_change', 'value'] * 100:.1f}",
        f"{equal['sampled'].sum():,} games, {equal['unavailable'].sum()} of them unavailable",
        f"{studios['developer', '5: 2+ prior hits']:.1%} of games",
        f"against {studios['developer', '1: no prior paid game']:.1%}",
        f"to {sales['ridge']:.1%}, from {sales['refit_median_multiplier']:.1%}",
        f"({cyber.loc[('Patch 1.5', 'after_until_sales_halt'), 'volume_ratio_vs_before']:.1f}x to "
        f"{cyber.loc[('Patch 1.6 + Edgerunners', 'after'), 'volume_ratio_vs_before']:.1f}x more per day)",
        f"from {launch['positive'] / launch.sum():.1%} positive at launch to "
        f"{cyber.loc[('Latest 12 months', 'steady_state'), 'positive_share']:.1%}",
        f"${lock['payoff']['gain_hit_usd'] / 1000:.0f}k gain", f"probability of {lock['tau_star']:.3f}",
        f"0.593 to {ablation['main'] - 1e-5:.3f}", f"falls to {ablation['no price'] + 1e-5:.3f}",
        f"allowlist of {len(cfg.PRELAUNCH_FEATURES)} inputs",
        f"{ratio['Inscryption']:.1f}x the official units of *Inscryption*",
        f"{ratio['Hollow Knight (2017)']:.1f}x those of *Hollow Knight (2017)*",
        f"{ratio['Stardew Valley']:.2f}x for *Stardew Valley*",
        "gave {:.0f}, {:.0f} and {:.0f} PC units per review".format(*pc)]
    missing = [c for c in claims if c not in flat]
    audit.check("readme", "figures_not_matching_artifacts", not missing, len(missing),
                "; ".join(missing) or f"{len(claims)} statements")
    links = [x for x in re.findall(r"\]\(([^)]+)\)", text) if not x.startswith("http")]
    dead = [x for x in links if not (cfg.ROOT / x).exists()]
    audit.check("readme", "dead_local_links", not dead, len(dead), ", ".join(dead) or f"{len(links)} links")


def check_isolated(audit) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder = Path(name)
        for item in APP_FILES:
            source = cfg.ROOT / item
            if source.is_dir():
                shutil.copytree(source, folder / item, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy(source, folder / item)
        done = subprocess.run([sys.executable, "-m", "src.check_app", "--render-only"], cwd=folder,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        last = (done.stdout.strip() or done.stderr.strip() or "no output").splitlines()[-1]
        audit.check("isolation", "pages_run_without_data_or_pipeline", done.returncode == 0,
                    done.returncode, last)


def check_size(audit) -> None:
    app_data = sum(p.stat().st_size for p in cfg.APP_DATA_DIR.iterdir())
    audit.check("artifacts", "app_data_bytes", app_data < cfg.MAX_APP_DATA_BYTES, app_data, "limit 1 MB")
    total = sum(p.stat().st_size for p in (cfg.ROOT / "outputs").rglob("*") if p.is_file())
    audit.check("artifacts", "outputs_bytes", total < cfg.MAX_OUTPUTS_BYTES, total, "limit 5 MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--render-only", action="store_true",
                        help="only open the pages, with every pipeline import blocked")
    if parser.parse_args().render_only:
        sys.meta_path.insert(0, Blocker())
        print(f"[OK] {render_all()} page runs without an error")
        return
    from src.build_warehouse import Audit
    from src.retention_features import print_audit

    audit = Audit()
    check_simulator(audit)
    check_equal_time(audit)
    check_readme(audit)
    check_isolated(audit)
    check_size(audit)
    print_audit(audit)
    print(f"[OK] {len(audit.rows)} checks passed")


if __name__ == "__main__":
    main()

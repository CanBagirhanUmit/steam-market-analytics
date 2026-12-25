"""Calibrate the frozen pre-launch model and choose the publisher's signing threshold.

Usage (from the project root, after src.train_prelaunch):
    .venv/Scripts/python.exe -m src.calibrate_decide                # 2023 only, writes the lock
    .venv/Scripts/python.exe -m src.calibrate_decide --final-test   # 2024, once, after approval

Everything is chosen on Validation B (2023), cross-fitted by developer. The default run never
loads a 2024 row. The final test fits nothing: it applies the locked calibrator and threshold.
"""

import argparse
import hashlib
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from src import config as cfg
from src.cluster_archetypes import BLUE, GRAY, INK, MUTED, PLOT_STYLE, save_figure
from src.decision import EPS, apply_calibrator, break_even, encode, game_payoffs
from src.retention_features import wilson, write_csv
from src.train_prelaunch import cluster_weights, features_hash, interval, load, predict, score

TARGET = cfg.PRELAUNCH_TARGET
METHODS = ("raw", "prior_shift", "intercept_shift", "platt", "isotonic")
LABELS = {"raw": "Raw", "prior_shift": "Textbook prior shift", "intercept_shift": "Intercept shift",
          "platt": "Platt", "isotonic": "Isotonic"}
BANDS = (0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1)
TEST_OUTPUTS = ("test_predictions", "decision_test_calibration", "decision_test_reliability",
                "decision_test_policies", "decision_test_threshold_curve", "decision_test_sensitivity")


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen() -> tuple[object, dict]:
    """The Session 4 headline model, only if neither it nor its features have changed."""
    settings = json.loads(cfg.PRELAUNCH_SETTINGS_PATH.read_text(encoding="utf-8"))
    if (settings["models_sha256"], settings["features_sha256"]) != (
            sha(cfg.PRELAUNCH_MODEL_PATH), features_hash()):
        raise SystemExit("the Session 4 models or features changed; they must stay frozen")
    return joblib.load(cfg.PRELAUNCH_MODEL_PATH)[settings["chosen_model"]], settings


# ---------------------------------------------------------------- calibration

def fit_calibrator(method: str, p, y, train_rate: float) -> dict:
    p, y = np.clip(np.asarray(p, float), EPS, 1 - EPS), np.asarray(y)
    if method == "raw":
        return {"method": method, "intercept": 0.0, "slope": 1.0}
    if method == "prior_shift":  # uses only the two hit rates; assumes nothing else changed
        return {"method": method, "intercept": float(logit(y.mean()) - logit(train_rate)), "slope": 1.0}
    if method == "intercept_shift":  # maximum likelihood with the slope fixed at 1
        shift = brentq(lambda a: expit(logit(p) + a).mean() - y.mean(), -10, 10)
        return {"method": method, "intercept": float(shift), "slope": 1.0}
    if method == "platt":
        fit = LogisticRegression(alpha=0).fit(logit(p)[:, None], y)
        return {"method": method, "intercept": float(fit.intercept_[0]), "slope": float(fit.coef_[0, 0])}
    fit = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(p, y)
    return {"method": method, "x": fit.X_thresholds_.tolist(), "y": fit.y_thresholds_.tolist()}


def folds(frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Developer-grouped folds: no studio is in both the fitting and the scoring part."""
    splitter = StratifiedGroupKFold(cfg.CALIBRATION_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED)
    return list(splitter.split(frame, frame[TARGET], frame["dev_cluster"]))


def cross_fit(method: str, p, y, parts, train_rate: float) -> np.ndarray:
    out = np.full(len(y), np.nan)
    for fit, held_out in parts:
        out[held_out] = apply_calibrator(fit_calibrator(method, p[fit], y[fit], train_rate), p[held_out])
    return out


def game_log_loss(y, p) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -np.where(y == 1, np.log(p), np.log1p(-p))


def weighted_mean(values, weights) -> np.ndarray:
    return weights @ values / weights.sum(1)


def calibration_table(y, scores: dict, weights, train_rate: float, split: str,
                      reference: str) -> pd.DataFrame:
    """Metrics per method, with paired intervals for the log-loss gain over `reference`."""
    rows, base = [], game_log_loss(y, scores[reference])
    keep = ("n", "hits", "hit_rate", "mean_predicted", "brier", "brier_skill", "log_loss",
            "calibration_slope", "calibration_shift", "pr_auc", "roc_auc")
    for method, p in scores.items():
        full = score(y, p, train_rate)
        gain = base - game_log_loss(y, p)
        low, high = interval(weighted_mean(gain, weights))
        brier = interval(weighted_mean((y - p) ** 2, weights))
        rows.append({"split": split, "method": method, **{k: full[k] for k in keep},
                     "brier_low": brier[0], "brier_high": brier[1], "reference": reference,
                     "log_loss_gain": gain.mean(), "log_loss_gain_low": low, "log_loss_gain_high": high})
    return pd.DataFrame(rows)


def choose_calibrator(table: pd.DataFrame) -> str:
    """Rule fixed in advance: keep the default unless another method is clearly better."""
    better = table[table["log_loss_gain_low"] > 0]
    return cfg.CALIBRATION_DEFAULT if better.empty else better.loc[better["log_loss_gain"].idxmax(), "method"]


def reliability(y, scores: dict, split: str) -> pd.DataFrame:
    """Predicted against observed hit rate in fixed probability bands."""
    rows = []
    for method, p in scores.items():
        band = np.clip(np.digitize(p, BANDS) - 1, 0, len(BANDS) - 2)
        for i in range(len(BANDS) - 1):
            chosen = band == i
            if chosen.any():
                n, hits = int(chosen.sum()), int(y[chosen].sum())
                low, high = wilson(hits, n)
                rows.append({"split": split, "method": method, "band_low": BANDS[i],
                             "band_high": BANDS[i + 1], "n": n, "hits": hits,
                             "mean_predicted": p[chosen].mean(), "hit_rate": hits / n,
                             "hit_rate_low": float(low), "hit_rate_high": float(high)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- payoffs

def payoff_matrix(train: pd.DataFrame) -> dict:
    """Payoffs per signed game. The anchor is a Train median and an uncalibrated sales proxy."""
    hits = train[train[TARGET] == 1]
    gross = float((hits["reviews_all_games"] * cfg.SALES_PER_REVIEW_ASSUMPTION * hits["list_price"]).median())
    share = cfg.STEAM_NET_SHARE * cfg.REALISED_PRICE_SHARE * cfg.PUBLISHER_SHARE
    gain, loss = gross * share - cfg.DEAL_STAKE_USD, float(cfg.DEAL_STAKE_USD)
    return {"stake_usd": loss, "owners_per_review_assumption": cfg.SALES_PER_REVIEW_ASSUMPTION,
            "median_hit_gross_proxy_usd": gross, "steam_net_share": cfg.STEAM_NET_SHARE,
            "realised_price_share": cfg.REALISED_PRICE_SHARE, "publisher_share": cfg.PUBLISHER_SHARE,
            "net_share_of_gross": share, "flop_recoup_usd": 0.0, "gain_hit_usd": gain,
            "loss_flop_usd": loss, "gain_loss_ratio": gain / loss}


def best_threshold(y, p, gain: float, loss: float) -> float:
    totals = [game_payoffs(y, p >= t, gain, loss).sum() for t in cfg.THRESHOLD_GRID]
    return cfg.THRESHOLD_GRID[int(np.argmax(totals))]


def searched_payoffs(method, p, y, parts, train_rate, gain, loss) -> tuple[np.ndarray, list[float]]:
    """Payoffs when the threshold is searched on four folds and applied to the fifth."""
    out, found = np.zeros(len(y)), []
    for fit, held_out in parts:
        calibrator = fit_calibrator(method, p[fit], y[fit], train_rate)
        found.append(best_threshold(y[fit], apply_calibrator(calibrator, p[fit]), gain, loss))
        signed = apply_calibrator(calibrator, p[held_out]) >= found[-1]
        out[held_out] = game_payoffs(y[held_out], signed, gain, loss)
    return out, found


def top_share(p, share: float = 0.1) -> np.ndarray:
    signed = np.zeros(len(p), bool)
    signed[np.argsort(-p, kind="stable")[:round(len(p) * share)]] = True
    return signed


def policies(p_raw, p_cal, tau: float) -> dict[str, np.ndarray]:
    return {"calibrated, tau*": p_cal >= tau, "raw, tau*": p_raw >= tau,
            "calibrated, 0.50": p_cal >= 0.5, "raw, 0.50": p_raw >= 0.5,
            "top 10% of scores": top_share(p_raw), "sign all": np.ones(len(p_raw), bool),
            "sign none": np.zeros(len(p_raw), bool)}


def policy_table(y, signed_by: dict, weights, gain: float, loss: float, split: str) -> pd.DataFrame:
    """Net payoff of each policy, and its paired difference from the tau* policy."""
    rows, main = [], game_payoffs(y, signed_by["calibrated, tau*"], gain, loss)
    perfect = gain * y.sum()
    for name, signed in signed_by.items():
        value = game_payoffs(y, signed, gain, loss)
        tp, n = int(y[signed].sum()), int(signed.sum())
        low, high = interval(weights @ value)
        diff_low, diff_high = interval(weights @ (main - value))
        rows.append({"split": split, "policy": name, "games": len(y), "signed": n, "hits_signed": tp,
                     "flops_signed": n - tp, "hits_missed": int(y.sum()) - tp,
                     "precision": tp / n if n else np.nan, "recall": tp / y.sum(),
                     "net_payoff_usd": value.sum(), "net_payoff_low": low, "net_payoff_high": high,
                     "payoff_per_signed_usd": value.sum() / n if n else np.nan,
                     "return_on_stake": value.sum() / (n * loss) if n else np.nan,
                     "forgone_hit_gain_usd": gain * (y.sum() - tp),
                     "share_of_perfect": value.sum() / perfect,
                     "tau_star_advantage_usd": (main - value).sum(),
                     "tau_star_advantage_low": diff_low, "tau_star_advantage_high": diff_high})
    return pd.DataFrame(rows)


def threshold_curve(y, p, weights, gain: float, loss: float, split: str) -> pd.DataFrame:
    rows = []
    for t in cfg.THRESHOLD_GRID:
        signed = p >= t
        value = game_payoffs(y, signed, gain, loss)
        low, high = interval(weights @ value)
        rows.append({"split": split, "threshold": t, "signed": int(signed.sum()),
                     "hits_signed": int(y[signed].sum()), "net_payoff_usd": value.sum(),
                     "net_payoff_low": low, "net_payoff_high": high})
    return pd.DataFrame(rows)


def hindsight_best(y, p, ratio: float) -> float:
    """Highest payoff any single threshold could reach, in stakes, knowing the outcomes."""
    order = np.argsort(-p, kind="stable")
    last_of_tie = np.append(np.flatnonzero(np.diff(p[order])), len(p) - 1)
    return max(0.0, float(np.cumsum(np.where(y[order] == 1, ratio, -1.0))[last_of_tie].max()))


def sensitivity(y, p_raw, p_cal, payoff: dict, split: str) -> pd.DataFrame:
    """Every gain-to-loss ratio, in units of the stake, so no dollar anchor is involved.

    `used_*` columns: what happens when the threshold was set for a different ratio.
    """
    rows, base_ratio = [], payoff["gain_loss_ratio"]
    per_owner = payoff["net_share_of_gross"] * payoff["median_hit_gross_proxy_usd"] \
        / payoff["owners_per_review_assumption"]
    for ratio in sorted((*cfg.GAIN_LOSS_RATIOS, base_ratio)):
        def total(signed):
            return game_payoffs(y, signed, ratio, 1.0).sum()
        tau = break_even(ratio, 1.0)
        right = total(p_cal >= tau)
        row = {"split": split, "gain_loss_ratio": ratio, "is_base_case": int(ratio == base_ratio),
               "owners_per_review_equivalent": (ratio + 1) * payoff["stake_usd"] / per_owner,
               "break_even_tau": tau, "signed": int((p_cal >= tau).sum()),
               "net_payoff_stakes": right, "raw_050_stakes": total(p_raw >= 0.5),
               "calibrated_050_stakes": total(p_cal >= 0.5), "top_decile_stakes": total(top_share(p_raw)),
               "sign_all_stakes": total(np.ones(len(y), bool)),
               "best_in_hindsight_stakes": hindsight_best(y, p_cal, ratio)}
        for assumed in (0.5, 1, base_ratio, 5, 10):
            label = "base" if assumed == base_ratio else f"{assumed:g}"
            row[f"used_ratio_{label}_stakes"] = total(p_cal >= break_even(assumed, 1.0))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def draw_reliability(bands: pd.DataFrame, table: pd.DataFrame, chosen: str, folder) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), layout="constrained")
    losses = table.set_index("method")["log_loss"]
    for ax, top in zip(axes, (1.0, 0.22)):
        for method, color in (("raw", GRAY), (chosen, BLUE)):
            r = bands[bands["method"] == method]
            r = r[r["mean_predicted"] <= top]
            ax.errorbar(r["mean_predicted"], r["hit_rate"], color=color, marker="o", ms=6, lw=2,
                        elinewidth=1, label=f"{LABELS[method]} (log loss {losses[method]:.4f})",
                        yerr=[r["hit_rate"] - r["hit_rate_low"], r["hit_rate_high"] - r["hit_rate"]])
        ax.plot([0, top], [0, top], color=MUTED, lw=1, ls="--", label="Perfect calibration")
        ax.set(xlim=(0, top), ylim=(0, top), xlabel="mean predicted probability")
    axes[0].set(title="All probability bands (95% intervals)", ylabel="observed hit rate")
    axes[1].set(title="Zoom on low probabilities")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Calibration on 2023 releases, cross-fitted by developer", x=0.01, ha="left")
    save_figure(fig, folder, "decision_reliability")


def draw_payoff(curve: pd.DataFrame, table: pd.DataFrame, tau: float, folder) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    shown = curve[curve["threshold"] >= 0.05]
    x, scale = shown["threshold"], 1e6
    ax.fill_between(x, shown["net_payoff_low"] / scale, shown["net_payoff_high"] / scale,
                    color=BLUE, alpha=0.15, lw=0, label="95% interval (developers resampled)")
    ax.plot(x, shown["net_payoff_usd"] / scale, color=BLUE, lw=2, label="Calibrated model")
    rows = table.set_index("policy")["net_payoff_usd"] / scale
    ax.axhline(rows["top 10% of scores"], color=MUTED, lw=1.2, ls=":",
               label=f"Top 10% of scores: \\${rows['top 10% of scores']:.1f}M")
    ax.axhline(0, color=MUTED, lw=1)
    for at, name, text, offset in ((tau, "calibrated, tau*", f"tau* = {tau:.3f}", (-40, -48)),
                                   (0.5, "calibrated, 0.50", "0.50", (10, -48))):
        ax.plot(at, rows[name], "o", color=INK, ms=7, mec="white", mew=1.5)
        ax.annotate(f"{text}: \\${rows[name]:.1f}M", (at, rows[name]), xytext=offset, color=INK,
                    textcoords="offset points", fontsize=9, arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.set(xlabel="signing threshold on the calibrated probability", xlim=(0.05, 0.99),
           ylabel="net payoff proxy, \\$ million")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Payoff proxy from 2023 releases by signing threshold\n"
                 "Assumed \\$50k stake, \\$0 recouped on a flop, 30 owners per review", x=0)
    save_figure(fig, folder, "decision_payoff_threshold")


def draw_sensitivity(table: pd.DataFrame, folder) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained")
    x, base = table["gain_loss_ratio"], table[table["is_base_case"] == 1].iloc[0]
    ticks = [0.5, 1, 2, 5, 10]
    axes[0].plot(x, table["break_even_tau"], color=BLUE, lw=2, marker="o", ms=5)
    axes[0].annotate(f"base case: {base['gain_loss_ratio']:.2f} -> {base['break_even_tau']:.3f}",
                     (base["gain_loss_ratio"], base["break_even_tau"]), xytext=(14, 18), color=INK,
                     textcoords="offset points", fontsize=9, arrowprops={"arrowstyle": "-", "color": MUTED})
    axes[0].set(title="Break-even threshold", ylabel="calibrated probability needed to sign", ylim=(0, 0.75))
    for column, label, style in (("net_payoff_stakes", "Threshold set for the true ratio", (BLUE, "-", 2.2)),
                                 ("used_ratio_base_stakes", "Base-case threshold kept", (INK, "--", 1.4)),
                                 ("top_decile_stakes", "Top 10% of scores", (MUTED, ":", 1.6)),
                                 ("raw_050_stakes", "Raw probability, 0.50", (GRAY, "-", 1.6))):
        # Relative to the best threshold in hindsight, so every ratio fits on one axis.
        share = table[column] / table["best_in_hindsight_stakes"]
        axes[1].plot(x, share, color=style[0], ls=style[1], lw=style[2], label=label)
    axes[1].set(title="Payoff as a share of the best threshold in hindsight", ylim=(-0.5, 1.05),
                ylabel="1 = nothing lost")
    axes[1].axhline(0, color=MUTED, lw=1)
    axes[1].legend(frameon=False, loc="lower right")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("gain on a hit / loss on a flop (log scale)")
    fig.suptitle("How the decision depends on the gain-to-loss ratio, 2023 releases", x=0.01, ha="left")
    save_figure(fig, folder, "decision_sensitivity")


# ---------------------------------------------------------------- runs

def print_tables(*tables: pd.DataFrame) -> None:
    pd.set_option("display.width", 220)
    for table in tables:
        print(table.round(4).T.to_string() + "\n")


def run_validation() -> None:
    if any((cfg.APP_DATA_DIR / f"{name}.csv").exists() for name in TEST_OUTPUTS):
        raise SystemExit("the final test has been run; the calibrator and tau* are frozen")
    model, prelaunch = load_frozen()
    data, train_rate = load(("train", "val_b")), prelaunch["train_hit_rate"]
    frame = data["val_b"]
    y, p_raw = frame[TARGET].to_numpy(), predict(model, frame)
    parts, weights = folds(frame), cluster_weights(frame["dev_cluster"])

    scores = {m: cross_fit(m, p_raw, y, parts, train_rate) for m in METHODS}
    table = calibration_table(y, scores, weights, train_rate, "val_b", cfg.CALIBRATION_DEFAULT)
    chosen = choose_calibrator(table)
    table["chosen"] = (table["method"] == chosen).astype(int)
    calibrator, p_cal = fit_calibrator(chosen, p_raw, y, train_rate), scores[chosen]

    payoff = payoff_matrix(data["train"])
    gain, loss = payoff["gain_hit_usd"], payoff["loss_flop_usd"]
    closed = break_even(gain, loss)
    searched, found = searched_payoffs(chosen, p_raw, y, parts, train_rate, gain, loss)
    extra = searched - game_payoffs(y, p_cal >= closed, gain, loss)
    low, high = interval(weights @ extra)
    # Rule fixed in advance: a searched threshold must earn clearly more than break-even.
    tau = best_threshold(y, p_cal, gain, loss) if low > 0 else closed
    choice = {"rule": "break-even unless a cross-fitted search earns clearly more",
              "source": "search" if low > 0 else "break_even", "break_even_tau": closed,
              "searched_tau_by_fold": found, "search_minus_break_even_usd": float(extra.sum()),
              "search_minus_break_even_low": low, "search_minus_break_even_high": high}

    signed = policy_table(y, policies(p_raw, p_cal, tau), weights, gain, loss, "val_b")
    curve = threshold_curve(y, p_cal, weights, gain, loss, "val_b")
    ratios = sensitivity(y, p_raw, p_cal, payoff, "val_b")
    bands = reliability(y, scores, "val_b")
    for name, out in {"calibration": table, "reliability": bands, "policies": signed,
                      "threshold_curve": curve, "sensitivity": ratios}.items():
        write_csv(out.round(6), cfg.APP_DATA_DIR / f"decision_{name}.csv")
    plt.rcParams.update(PLOT_STYLE)
    draw_reliability(bands, table, chosen, cfg.FIGURES_DIR)
    draw_payoff(curve, signed, tau, cfg.FIGURES_DIR)
    draw_sensitivity(ratios, cfg.FIGURES_DIR)

    joblib.dump({"calibrator": calibrator, "tau": tau, "payoff": payoff,
                 "shap_centre": encode(model, data["train"]).mean(0)},
                cfg.DECISION_ARTIFACT_PATH, compress=3)
    settings = {"model": prelaunch["chosen_model"], "calibrator": calibrator, "tau_star": tau,
                "tau_choice": choice, "payoff": payoff, "train_hit_rate": train_rate,
                "chosen_on": "2023 releases, cross-fitted by developer",
                "models_sha256": sha(cfg.PRELAUNCH_MODEL_PATH), "features_sha256": features_hash(),
                "decision_artifact_sha256": sha(cfg.DECISION_ARTIFACT_PATH)}
    cfg.DECISION_SETTINGS_PATH.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print_tables(table, signed, ratios)
    print(json.dumps({"calibrator": calibrator, "tau_star": tau, **choice, **payoff}, indent=1))
    print("[OK] calibrator and tau* locked on 2023; 2024 was not loaded")


def run_final_test(split: str = "test", folder=cfg.APP_DATA_DIR,
                   lock=cfg.DECISION_SETTINGS_PATH) -> pd.DataFrame:
    """Apply the locked calibrator and threshold once. Nothing is fitted or chosen here."""
    if any((folder / f"{name}.csv").exists() for name in TEST_OUTPUTS):
        raise SystemExit("final-test results already exist: the final test runs once")
    if not lock.exists():
        raise SystemExit("no lock: run the 2023 step first")
    settings = json.loads(lock.read_text(encoding="utf-8"))
    model, _ = load_frozen()
    if (settings["models_sha256"], settings["features_sha256"], settings["decision_artifact_sha256"]) != (
            sha(cfg.PRELAUNCH_MODEL_PATH), features_hash(), sha(cfg.DECISION_ARTIFACT_PATH)):
        raise SystemExit("models, features or the decision artifact changed since the lock")
    payoff, tau = settings["payoff"], settings["tau_star"]
    gain, loss = payoff["gain_hit_usd"], payoff["loss_flop_usd"]
    frame = load((split,))[split]
    y, p_raw = frame[TARGET].to_numpy(), predict(model, frame)
    p_cal = apply_calibrator(settings["calibrator"], p_raw)
    weights = cluster_weights(frame["dev_cluster"])
    scores = {"raw": p_raw, settings["calibrator"]["method"]: p_cal}
    signed = policy_table(y, policies(p_raw, p_cal, tau), weights, gain, loss, split)
    results = {
        "test_predictions": pd.DataFrame({"appid": frame["appid"], "hit": y, "p_raw": p_raw.round(4),
                                          "p_calibrated": p_cal.round(4)}),
        "decision_test_calibration": calibration_table(y, scores, weights, settings["train_hit_rate"],
                                                       split, "raw"),
        "decision_test_reliability": reliability(y, scores, split),
        "decision_test_policies": signed,
        "decision_test_threshold_curve": threshold_curve(y, p_cal, weights, gain, loss, split),
        "decision_test_sensitivity": sensitivity(y, p_raw, p_cal, payoff, split)}
    for name, out in results.items():
        write_csv(out.round(6), folder / f"{name}.csv")
    print_tables(results["decision_test_calibration"], signed)
    return signed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final-test", action="store_true",
                        help="apply the locked calibrator and tau* to 2024; runs once")
    if parser.parse_args().final_test:
        run_final_test()
    else:
        run_validation()


if __name__ == "__main__":
    main()

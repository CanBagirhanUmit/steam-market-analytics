"""Tune, compare and explain the pre-launch traction models on Validation.

Usage (from the project root, after src.prelaunch_features):
    .venv/Scripts/python.exe -m src.train_prelaunch                # Train + Validation only
    .venv/Scripts/python.exe -m src.train_prelaunch --final-test   # once, with frozen models

Validation A (2022) picks hyperparameters. Validation B (2023) picks the model and is used for
every comparison. The default run never loads a 2024 row. The final test refits nothing: it
scores the saved models and refuses to run a second time.
"""

import argparse
import hashlib
import json
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config as cfg
from src.cluster_archetypes import BLUE, GRAY, INK, MUTED, PLOT_STYLE, save_figure
from src.retention_features import write_csv

DUMMY, LOGREG, LGBM = "dummy", "logistic_regression", "lightgbm"
LABELS = {DUMMY: "Dummy (Train hit rate)", LOGREG: "Logistic regression", LGBM: "LightGBM"}
FEATURES = list(cfg.PRELAUNCH_FEATURES)
CALENDAR = ["release_month", "release_weekday"]
LOGREG_GRID = [{"alpha": a, "l1_ratio": r} for a in (1000, 300, 100, 30, 10, 1)
               for r in (0.0, 0.5, 1.0)]
WORKERS, THREADS = 6, 2
VALIDATION = ("val_a", "val_b")
MIN_HITS = 20                 # smaller segments get counts but no ranking metrics


def parallel(calls):
    return joblib.Parallel(n_jobs=WORKERS)(calls)


# ---------------------------------------------------------------- data

def load(splits: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Read only the requested splits, so a Validation run cannot touch 2024."""
    table = pd.read_parquet(cfg.PRELAUNCH_FEATURES_PATH, filters=[("split", "in", list(splits))])
    if set(table["split"]) != set(splits):
        raise SystemExit("splits missing; run src.prelaunch_features")
    return {s: table[table["split"] == s].reset_index(drop=True) for s in splits}


def features_hash() -> str:
    return hashlib.sha256(cfg.PRELAUNCH_FEATURES_PATH.read_bytes()).hexdigest()


# ---------------------------------------------------------------- models

def make_logreg(features: list[str], alpha: float, l1_ratio: float):
    calendar = [f for f in features if f in CALENDAR]
    counts = [f for f in features if f not in CALENDAR]
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                  StandardScaler()), counts),
        ("calendar", OneHotEncoder(handle_unknown="ignore"), calendar)])
    return make_pipeline(prepare, LogisticRegression(
        alpha=alpha, l1_ratio=l1_ratio, solver="saga", max_iter=3000, tol=1e-3,
        random_state=cfg.RANDOM_SEED))


def make_lgbm(params: dict, trees: int, seed: int = cfg.RANDOM_SEED) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=trees, subsample_freq=1, random_state=seed, n_jobs=THREADS,
        deterministic=True, force_col_wise=True, verbose=-1, **params)


def lgbm_candidates() -> list[dict]:
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    return [{"learning_rate": float(rng.choice([0.02, 0.03, 0.05])),
             "num_leaves": int(rng.choice([7, 15, 31, 63])),
             "min_child_samples": int(rng.choice([20, 50, 100, 200])),
             "colsample_bytree": float(rng.choice([0.4, 0.6, 0.8])),
             "subsample": float(rng.choice([0.6, 0.8, 1.0])),
             "reg_lambda": float(rng.choice([0, 1, 5, 20]))}
            for _ in range(cfg.LGBM_SEARCH_TRIALS)]


def predict(model, rows: pd.DataFrame, features: list[str] = FEATURES) -> np.ndarray:
    return model.predict_proba(rows[features])[:, 1]


def tune(data) -> tuple[dict, pd.DataFrame]:
    """Fit on Train, choose by PR-AUC on Validation A."""
    train, val = data["train"], data["val_a"]
    y, y_val = train[cfg.PRELAUNCH_TARGET], val[cfg.PRELAUNCH_TARGET]

    def logreg(params):
        model = make_logreg(FEATURES, **params).fit(train[FEATURES], y)
        return model, params, {}

    def boosted(params):
        model = make_lgbm(params, cfg.LGBM_MAX_TREES)
        model.fit(train[FEATURES], y, eval_X=val[FEATURES], eval_y=y_val,
                  eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOPPING, verbose=False)])
        return model, params, {"trees": model.best_iteration_}

    best, rows = {}, []
    for name, fit, grid in ((LOGREG, logreg, LOGREG_GRID), (LGBM, boosted, lgbm_candidates())):
        top = -1.0
        for model, params, extra in parallel(joblib.delayed(fit)(p) for p in grid):
            p = predict(model, val)
            pr_auc = average_precision_score(y_val, p)
            rows.append({"model": name, "val_a_pr_auc": pr_auc, "val_a_log_loss": log_loss(y_val, p),
                         "params": json.dumps(params | extra)})
            if pr_auc > top:
                top, best[name] = pr_auc, {"params": params, **extra}
    table = pd.DataFrame(rows).sort_values(["model", "val_a_pr_auc"], ascending=[True, False])
    return best, table


def fit_models(train: pd.DataFrame, best: dict) -> dict:
    x, y = train[FEATURES], train[cfg.PRELAUNCH_TARGET]
    return {DUMMY: DummyClassifier(strategy="prior").fit(x, y),
            LOGREG: make_logreg(FEATURES, **best[LOGREG]["params"]).fit(x, y),
            LGBM: make_lgbm(best[LGBM]["params"], best[LGBM]["trees"]).fit(x, y)}


# ---------------------------------------------------------------- metrics

def top_decile(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Hit rate among the top 10% of scores, and the share of all hits found there."""
    if np.ptp(p) == 0:
        return y.mean(), 0.1
    chosen = y[np.argsort(-p, kind="stable")[:round(len(y) / 10)]]
    return chosen.mean(), chosen.sum() / y.sum()


def score(y, p, train_rate: float) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    precision, recall = top_decile(y, p)
    z = logit(p)
    slope = np.nan
    if np.ptp(p) > 0:
        slope = LogisticRegression(alpha=0).fit(z[:, None], y).coef_[0, 0]
    brier = brier_score_loss(y, p)
    return {"n": len(y), "hits": int(y.sum()), "hit_rate": y.mean(), "mean_predicted": p.mean(),
            "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier": brier,
            # Skill against always predicting the Train hit rate, the only rate known in advance.
            "brier_skill": 1 - brier / np.mean((y - train_rate) ** 2),
            "log_loss": log_loss(y, p), "calibration_slope": slope,
            # Log-odds shift that would make the mean prediction match; below 0 = over-predicting.
            "calibration_shift": brentq(lambda a: expit(z + a).mean() - y.mean(), -10, 10),
            "top_decile_precision": precision, "top_decile_recall": recall,
            "top_decile_lift": precision / y.mean()}


def cluster_weights(clusters: pd.Series) -> np.ndarray:
    """Bootstrap weights that resample whole developers, one row per draw."""
    codes, unique = pd.factorize(clusters)
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    draws = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)),
                            cfg.PRELAUNCH_BOOTSTRAPS)
    return draws[:, codes]


def weighted_metrics(y, p, weights: np.ndarray) -> dict[str, np.ndarray]:
    """PR-AUC, ROC-AUC and Brier for many weight vectors at once; same values as scikit-learn."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(-p, kind="stable")
    last_of_tie = np.append(np.flatnonzero(np.diff(p[order])), len(p) - 1)
    parts = []
    for block in np.array_split(weights, max(1, len(weights) // 100)):
        w = block[:, order].astype(float)
        hits = np.cumsum(w * y[order], axis=1)[:, last_of_tie]
        picked = np.cumsum(w, axis=1)[:, last_of_tie]
        hit_steps = np.diff(hits, axis=1, prepend=0)
        misses = picked - hits
        precision = np.divide(hits, picked, out=np.zeros_like(hits), where=picked > 0)
        area = (np.diff(misses, axis=1, prepend=0) * (hits - hit_steps / 2)).sum(1)
        parts.append(((hit_steps * precision).sum(1) / hits[:, -1],
                      area / (hits[:, -1] * misses[:, -1]),
                      block @ (y - p) ** 2 / block.sum(1)))
    return dict(zip(("pr_auc", "roc_auc", "brier"), map(np.concatenate, zip(*parts))))


def interval(values) -> tuple[float, float]:
    return tuple(np.quantile(values, [0.025, 0.975]))


def evaluate(models: dict, data: dict, splits, train_rate: float) -> tuple[pd.DataFrame, dict]:
    """Metrics per split and model, plus PR-AUC draws for paired comparisons."""
    rows, draws = [], {}
    for split in splits:
        frame = data[split]
        y, weights = frame[cfg.PRELAUNCH_TARGET], cluster_weights(frame["dev_cluster"])
        for name, model in models.items():
            p = predict(model, frame)
            row = {"split": split, "model": name, **score(y, p, train_rate)}
            resampled = weighted_metrics(y, p, weights)
            for label, values in resampled.items():
                row[f"{label}_low"], row[f"{label}_high"] = interval(values)
            draws[split, name] = resampled["pr_auc"]
            rows.append(row)
    return pd.DataFrame(rows), draws


def choose_model(draws: dict) -> tuple[str, dict]:
    """Rule fixed in advance: LightGBM must beat the simpler model clearly on Validation B."""
    low, high = interval(draws["val_b", LGBM] - draws["val_b", LOGREG])
    return (LGBM if low > 0 else LOGREG), {"lgbm_minus_logreg_pr_auc_low": low,
                                           "lgbm_minus_logreg_pr_auc_high": high}


def curves(models: dict, data: dict, splits) -> pd.DataFrame:
    """Predicted and observed hit rate by score decile (1 = highest scores)."""
    rows = []
    for split in splits:
        y = data[split][cfg.PRELAUNCH_TARGET].to_numpy()
        for name in (LOGREG, LGBM):
            p = predict(models[name], data[split])
            order = np.argsort(-p, kind="stable")
            for decile, chosen in enumerate(np.array_split(order, 10), start=1):
                low, high = stats.binomtest(int(y[chosen].sum()), len(chosen)).proportion_ci(
                    method="wilson")
                rows.append({"split": split, "model": name, "decile": decile, "n": len(chosen),
                             "hits": int(y[chosen].sum()), "mean_predicted": p[chosen].mean(),
                             "hit_rate": y[chosen].mean(), "hit_rate_low": low,
                             "hit_rate_high": high, "lift": y[chosen].mean() / y.mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ablations and sensitivity

def scenarios() -> dict[str, dict]:
    """What changes in each refit. Labels say when a variant uses information we do not trust."""
    def without(*groups):
        dropped = {f for g in groups for f in cfg.PRELAUNCH_FEATURE_GROUPS[g]}
        return [f for f in FEATURES if f not in dropped]

    history = [f for f in FEATURES if f.startswith(("dev_", "pub_"))]
    lagged = {("no history lag" if lag == 1 else f"history lag {lag} days"): {
        "kind": "ablation", "features": without("Developer history", "Publisher history")
        + [f"abl_lag{lag}_{f}" for f in history],
        "note": "sees prior hits too recent to be known"} for lag in cfg.HISTORY_LAG_ABLATIONS}
    out = {
        "main": {"kind": "main", "note": "reference"},
        "+ Early Access flag": {"kind": "ablation", "features": [*FEATURES, "abl_early_access"],
                                "note": "snapshot flag: not available at launch"},
        "+ next-14-day crowding": {"kind": "ablation",
                                   "features": [*FEATURES, "abl_crowding_next_14d"],
                                   "note": "needs competitors' future release dates"},
        "+ language counts": {"kind": "ablation", "note": "translations can be added after launch",
                              "features": [*FEATURES, "abl_n_languages", "abl_n_audio_languages"]},
        **lagged,
        "no studio history": {"kind": "ablation", "note": "all games treated as first-time",
                              "features": without("Developer history", "Publisher history")},
        "no price": {"kind": "ablation", "features": without("Price"),
                     "note": "price is the current list price"},
        "no crowding": {"kind": "ablation", "features": without("Launch crowding"), "note": ""},
        "raw $100+ prices": {"kind": "ablation", "note": "placeholder prices left in",
                             "features": [*without("Price"), "abl_list_price_raw"]},
    }
    out |= {f"target {t}+ reviews": {"kind": "sensitivity", "threshold": t,
                                     "note": "different target: compare lift, not PR-AUC"}
            for t in cfg.TARGET_SENSITIVITY_REVIEWS}
    out["without potential true zeros"] = {
        "kind": "sensitivity", "note": "drops games whose zero reviews are unconfirmed",
        "keep": lambda d: d["review_status"] != "potential_true_zero"}
    return out


def run_scenarios(data: dict, best: dict, train_rate: float) -> pd.DataFrame:
    """Refits of both models with frozen settings. LightGBM is averaged over several seeds."""
    plans = scenarios()

    def target(frame, plan):
        if "threshold" in plan:
            return (frame["reviews_all_games"] >= plan["threshold"]).astype(int)
        return frame[cfg.PRELAUNCH_TARGET]

    def kept(frame, plan):
        return frame[plan["keep"](frame)] if "keep" in plan else frame

    def run(name, scenario, seed):
        plan = plans[scenario]
        train, features = kept(data["train"], plan), plan.get("features", FEATURES)
        model = (make_logreg(features, **best[LOGREG]["params"]) if name == LOGREG
                 else make_lgbm(best[LGBM]["params"], best[LGBM]["trees"], seed))
        model.fit(train[features], target(train, plan))
        return {s: predict(model, kept(data[s], plan), features) for s in VALIDATION}

    seeds = {LOGREG: 1, LGBM: cfg.ABLATION_SEEDS}
    jobs = [(m, n, cfg.RANDOM_SEED + i) for m in seeds for n in plans for i in range(seeds[m])]
    results = parallel(joblib.delayed(run)(*job) for job in jobs)
    weights = {s: cluster_weights(data[s]["dev_cluster"]) for s in VALIDATION}
    reference, rows = {}, []
    for name in seeds:
        for scenario, plan in plans.items():
            runs = [r for job, r in zip(jobs, results) if job[:2] == (name, scenario)]
            for split in VALIDATION:
                y = target(kept(data[split], plan), plan)
                p = np.mean([r[split] for r in runs], axis=0)
                rate = target(data["train"], plan).mean() if "threshold" in plan else train_rate
                row = {"model": name, "scenario": scenario, "kind": plan["kind"], "split": split,
                       **score(y, p, rate)}
                if plan["kind"] != "sensitivity":  # same games and target: differences are paired
                    values = weighted_metrics(y, p, weights[split])["pr_auc"]
                    if scenario == "main":
                        reference[name, split] = (row["pr_auc"], values)
                    base, base_values = reference[name, split]
                    row["pr_auc_change"] = row["pr_auc"] - base
                    row["pr_auc_change_low"], row["pr_auc_change_high"] = interval(
                        values - base_values)
                rows.append(row | {"note": plan["note"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- interpretation

def permutation_groups(models: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """PR-AUC lost when a whole feature group is shuffled between games."""
    y = frame[cfg.PRELAUNCH_TARGET]
    base = {name: average_precision_score(y, predict(models[name], frame)) for name in (LOGREG, LGBM)}

    def run(name, group):
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        columns, drops = list(cfg.PRELAUNCH_FEATURE_GROUPS[group]), []
        for _ in range(cfg.PERMUTATION_REPEATS):
            shuffled = frame[FEATURES].copy()
            shuffled[columns] = frame[columns].to_numpy()[rng.permutation(len(frame))]
            drops.append(base[name] - average_precision_score(y, predict(models[name], shuffled)))
        return {"model": name, "group": group, "features": len(columns),
                "pr_auc_drop": np.mean(drops), "pr_auc_drop_sd": np.std(drops, ddof=1)}

    rows = parallel(joblib.delayed(run)(n, g) for n in base for g in cfg.PRELAUNCH_FEATURE_GROUPS)
    return pd.DataFrame(rows).sort_values(["model", "pr_auc_drop"], ascending=[True, False])


def tree_shap(model, frame: pd.DataFrame) -> tuple[np.ndarray, float]:
    explainer = shap.TreeExplainer(model)
    with warnings.catch_warnings():  # notice about the list format handled just below
        warnings.filterwarnings("ignore", message="LightGBM binary classifier")
        values = explainer.shap_values(frame[FEATURES])
    if isinstance(values, list):
        values = values[1]
    base = float(np.ravel(explainer.expected_value)[-1])
    raw = model.predict(frame[FEATURES], raw_score=True)
    return values, float(np.abs(values.sum(1) + base - raw).max())


def linear_shap(model, frame: pd.DataFrame, train: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Exact SHAP values of a linear model: coefficient x distance from the Train mean.

    One-hot calendar columns are added back together, so each raw input keeps one value.
    """
    def dense(rows):
        z = model[0].transform(rows[FEATURES])
        return z.toarray() if hasattr(z, "toarray") else z

    coef, centre = model[-1].coef_[0], dense(train).mean(0)
    parts = (dense(frame) - centre) * coef
    names = [n.split("__", 1)[1] for n in model[0].get_feature_names_out()]
    owner = [next(f for f in FEATURES if n == f or (f in CALENDAR and n.startswith(f"{f}_")))
             for n in names]
    values = np.column_stack([parts[:, [o == f for o in owner]].sum(1) for f in FEATURES])
    base = float(centre @ coef + model[-1].intercept_[0])
    raw = model.decision_function(frame[FEATURES])
    return values, float(np.abs(values.sum(1) + base - raw).max())


def shap_table(models: dict, frame: pd.DataFrame, train: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Mean |SHAP| per feature in log-odds, and the largest error in SHAP's additivity."""
    group = {f: g for g, fs in cfg.PRELAUNCH_FEATURE_GROUPS.items() for f in fs}
    results = {LOGREG: linear_shap(models[LOGREG], frame, train), LGBM: tree_shap(models[LGBM], frame)}
    rows = []
    for name, (values, _) in results.items():
        for i, feature in enumerate(FEATURES):
            varies = frame[feature].nunique() > 1 and np.ptp(values[:, i]) > 0
            rows.append({"model": name, "feature": feature, "group": group[feature],
                         "mean_abs_shap": np.abs(values[:, i]).mean(),
                         # Sign shows the usual direction; near 0 means no monotone pattern.
                         "direction_rho": stats.spearmanr(frame[feature], values[:, i])[0]
                         if varies else 0.0})
    table = pd.DataFrame(rows).sort_values(["model", "mean_abs_shap"], ascending=[True, False])
    return table, max(error for _, error in results.values())


def segments(frame: pd.DataFrame) -> dict[str, dict[str, pd.Series]]:
    price = pd.cut(frame["list_price"], [0, 5, 10, 20, 30, 100], right=False,
                   labels=["under $5", "$5-9.99", "$10-19.99", "$20-29.99", "$30-99.99"])
    hits, games = frame["dev_prior_hits"], frame["dev_prior_games"]
    return {
        "genre": {g: frame[c] == 1 for c, g in cfg.PRELAUNCH_GENRES.items()},
        "list price": {str(c): price == c for c in price.cat.categories},
        "developer history": {"no game 365+ days old": games == 0,
                              "prior games, no hit": (games > 0) & (hits == 0),
                              "1 prior hit": hits == 1, "2+ prior hits": hits >= 2},
        "outcome data": {"reviews observed": frame["review_status"] == "observed",
                         "zero or missing reviews": frame["review_status"] != "observed"},
    }


def error_analysis(name: str, p: np.ndarray, frame: pd.DataFrame, train_rate: float):
    """Where the chosen model ranks and calibrates badly, and its most confident mistakes."""
    y, rows = frame[cfg.PRELAUNCH_TARGET], []
    for dimension, masks in segments(frame).items():
        for segment, mask in masks.items():
            full = score(y[mask], p[mask], train_rate) if 0 < y[mask].sum() < mask.sum() else {}
            row = {"model": name, "dimension": dimension, "segment": segment, "n": int(mask.sum()),
                   "hits": int(y[mask].sum()), "hit_rate": y[mask].mean(),
                   "mean_predicted": p[mask].mean()}
            if row["hits"] >= MIN_HITS and full:
                row |= {k: full[k] for k in ("pr_auc", "roc_auc", "brier", "top_decile_lift")}
            rows.append(row)
    shown = frame[["appid", "name", "release_date", "list_price", "dev_prior_hits",
                   "pub_prior_hits", "review_status", "reviews_all_games"]].assign(predicted=p)
    missed = shown[y == 1].nsmallest(15, "predicted").assign(error="hit with a low score")
    flops = shown[y == 0].nlargest(15, "predicted").assign(error="non-hit with a high score")
    return pd.DataFrame(rows), pd.concat([missed, flops], ignore_index=True)


# ---------------------------------------------------------------- figures

def draw_figures(models, data, metrics, deciles, importance, shap_rows, ablations, chosen,
                 folder) -> None:
    plt.rcParams.update(PLOT_STYLE)
    colors = {LOGREG: GRAY, LGBM: BLUE}
    years = {s: cfg.PRELAUNCH_SPLITS[s][0] for s in VALIDATION}
    table = metrics.set_index(["split", "model"])

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True, layout="constrained")
    for ax, split in zip(axes, VALIDATION):
        y = data[split][cfg.PRELAUNCH_TARGET]
        for name in (LOGREG, LGBM):
            precision, recall, _ = precision_recall_curve(y, predict(models[name], data[split]))
            ax.plot(recall[:-1], precision[:-1], color=colors[name], lw=2,
                    label=f"{LABELS[name]}: {table.loc[(split, name), 'pr_auc']:.3f}")
        ax.axhline(y.mean(), color=MUTED, lw=1, ls="--", label=f"No skill: {y.mean():.3f}")
        role = "used for tuning" if split == "val_a" else "used for model choice"
        ax.set(title=f"{years[split]} releases ({role})", xlabel="recall (share of hits found)",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(title="PR-AUC", frameon=False, loc="upper right", alignment="left")
    axes[0].set_ylabel("precision (hit rate among picks)")
    fig.suptitle("Validation precision-recall, predicting 500+ reviews before launch", x=0.01, ha="left")
    save_figure(fig, folder, "prelaunch_precision_recall")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained")
    rows = deciles[deciles["split"] == "val_b"]
    for name in (LOGREG, LGBM):
        r = rows[rows["model"] == name]
        axes[0].errorbar(r["mean_predicted"], r["hit_rate"], color=colors[name], marker="o", ms=5,
                         lw=2, elinewidth=1, label=LABELS[name],
                         yerr=[r["hit_rate"] - r["hit_rate_low"], r["hit_rate_high"] - r["hit_rate"]])
    top = max(rows["mean_predicted"].max(), rows["hit_rate_high"].max()) * 1.05
    axes[0].plot([0, top], [0, top], color=MUTED, lw=1, ls="--", label="Perfect calibration")
    axes[0].set(title="Reliability by score decile (95% intervals)", xlabel="mean predicted probability",
                ylabel="observed hit rate", xlim=(0, top), ylim=(0, top))
    axes[0].legend(frameon=False, loc="upper left")
    for shift, name in ((-0.2, LOGREG), (0.2, LGBM)):
        r = rows[rows["model"] == name]
        axes[1].bar(r["decile"] + shift, r["lift"], width=0.36, color=colors[name], label=LABELS[name])
        axes[1].annotate(f"{r['lift'].iloc[0]:.1f}x", (1 + shift * 1.6, r["lift"].iloc[0]), ha="center",
                         xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK)
    axes[1].axhline(1, color=MUTED, lw=1, ls="--")
    axes[1].set(title="Lift by score decile (dashed = average game)", xticks=range(1, 11),
                xlabel="score decile (1 = highest)", ylabel="hit rate relative to all 2023 games")
    axes[1].grid(axis="x", visible=False)
    axes[1].legend(frameon=False)
    fig.suptitle("2023 releases: uncalibrated probabilities and ranking", x=0.01, ha="left")
    save_figure(fig, folder, "prelaunch_reliability_lift")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), layout="constrained")
    r = importance[importance["model"] == chosen].sort_values("pr_auc_drop")
    axes[0].barh(r["group"], r["pr_auc_drop"], height=0.6, color=BLUE)
    for value, at in zip(r["pr_auc_drop"], range(len(r))):
        axes[0].annotate(f"{value:.3f}", (max(value, 0), at), xytext=(4, 0), va="center",
                         textcoords="offset points", fontsize=8, color=INK)
    axes[0].set(title="Feature groups: PR-AUC lost when shuffled", xlabel="drop in PR-AUC",
                xlim=(min(0, r["pr_auc_drop"].min()), r["pr_auc_drop"].max() * 1.15))
    r = shap_rows[shap_rows["model"] == chosen].head(12).iloc[::-1]
    axes[1].barh(r["feature"], r["mean_abs_shap"], height=0.6, color=BLUE)
    for value, rho, at in zip(r["mean_abs_shap"], r["direction_rho"], range(len(r))):
        arrow = "higher raises" if rho > 0.3 else "higher lowers" if rho < -0.3 else "mixed"
        axes[1].annotate(arrow, (value, at), xytext=(4, 0), va="center",
                         textcoords="offset points", fontsize=8, color=INK)
    axes[1].set(title="Top 12 features: mean |SHAP|", xlabel="log-odds",
                xlim=(0, r["mean_abs_shap"].max() * 1.3))
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"What the {LABELS[chosen]} model relies on, 2023 releases (associations, not causes)", x=0.01, ha="left")
    save_figure(fig, folder, "prelaunch_importance")

    r = ablations[(ablations["split"] == "val_b") & (ablations["kind"] == "ablation")
                  & (ablations["model"] == chosen)]
    r = r.sort_values("pr_auc_change")
    fig, ax = plt.subplots(figsize=(8.4, 4.0), layout="constrained")
    change = r["pr_auc_change"]
    ax.errorbar(change, r["scenario"], fmt="o", color=BLUE, ms=7, elinewidth=1.5,
                xerr=[change - r["pr_auc_change_low"], r["pr_auc_change_high"] - change])
    for value, at in zip(change, range(len(r))):
        ax.annotate(f"{round(value, 3) + 0:+.3f}", (value, at), xytext=(0, 7), ha="center",
                    textcoords="offset points", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set(xlabel="change in 2023 PR-AUC against the main model (95% paired intervals)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{LABELS[chosen]} ablations. Languages, Early Access, next-14-day crowding and shorter lags use\n"
                 "information that may not have been available at launch", x=0)
    save_figure(fig, folder, "prelaunch_ablations")


# ---------------------------------------------------------------- runs

def round_table(table: pd.DataFrame) -> pd.DataFrame:
    return table.round(4)


class Timer:
    def __init__(self):
        self.start = time.perf_counter()

    def lap(self, label: str) -> None:
        now = time.perf_counter()
        print(f"  [{now - self.start:5.1f}s] {label}", flush=True)
        self.start = now


def run_validation() -> None:
    timer = Timer()
    data = load(("train", *VALIDATION))
    for folder in (cfg.APP_DATA_DIR, cfg.FIGURES_DIR, cfg.MODELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    if (cfg.APP_DATA_DIR / "prelaunch_test_metrics.csv").exists():
        raise SystemExit("the final test has been run; settings are frozen")
    train_rate = float(data["train"][cfg.PRELAUNCH_TARGET].mean())
    best, trials = tune(data)
    timer.lap("tuning")
    models = fit_models(data["train"], best)
    metrics, draws = evaluate(models, data, VALIDATION, train_rate)
    timer.lap("refit and bootstrap")
    chosen, comparison = choose_model(draws)
    ablations = run_scenarios(data, best, train_rate)
    timer.lap("ablations and sensitivity")
    deciles = curves(models, data, VALIDATION)
    importance = permutation_groups(models, data["val_b"])
    timer.lap("permutation importance")
    shap_rows, shap_error = shap_table(models, data["val_b"], data["train"])
    timer.lap("SHAP")
    errors, examples = error_analysis(chosen, predict(models[chosen], data["val_b"]),
                                      data["val_b"], train_rate)

    joblib.dump(models, cfg.PRELAUNCH_MODEL_PATH, compress=3)
    settings = {"chosen_model": chosen, "tuned": best, "model_choice": comparison,
                "features": FEATURES, "target": cfg.PRELAUNCH_TARGET, "splits": cfg.PRELAUNCH_SPLITS,
                "history_lag_days": cfg.HISTORY_LAG_DAYS, "train_hit_rate": train_rate,
                "shap_max_additivity_error": shap_error, "features_sha256": features_hash(),
                "models_sha256": hashlib.sha256(cfg.PRELAUNCH_MODEL_PATH.read_bytes()).hexdigest()}
    cfg.PRELAUNCH_SETTINGS_PATH.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    for name, table in {"validation_metrics": metrics, "tuning_trials": trials,
                        "ablations": ablations, "deciles": deciles, "importance": importance,
                        "shap_global": shap_rows, "error_segments": errors,
                        "error_examples": examples}.items():
        write_csv(round_table(table), cfg.APP_DATA_DIR / f"prelaunch_{name}.csv")
    draw_figures(models, data, metrics, deciles, importance, shap_rows, ablations, chosen,
                 cfg.FIGURES_DIR)

    pd.set_option("display.width", 220)
    print(metrics.drop(columns=["n", "hits"]).round(3).T.to_string())
    print(json.dumps({"tuned": best, "chosen": chosen, **comparison}, indent=1))
    print(ablations[["model", "scenario", "split", "hit_rate", "pr_auc", "pr_auc_change", "pr_auc_change_low",
                     "pr_auc_change_high", "roc_auc", "top_decile_lift"]].round(3).to_string(index=False))
    print(importance.round(4).to_string(index=False))
    print(shap_rows.groupby("model").head(12).round(3).to_string(index=False))
    print(errors.round(3).to_string(index=False))
    print("[OK] Validation only; 2024 was not loaded")


def run_final_test(split: str = "test", folder=cfg.APP_DATA_DIR) -> pd.DataFrame:
    """Score the frozen models once. No fitting, tuning or model choice happens here."""
    path = folder / f"prelaunch_{split}_metrics.csv"
    if path.exists():
        raise SystemExit(f"{path.name} already exists: the final test runs once")
    settings = json.loads(cfg.PRELAUNCH_SETTINGS_PATH.read_text(encoding="utf-8"))
    model_hash = hashlib.sha256(cfg.PRELAUNCH_MODEL_PATH.read_bytes()).hexdigest()
    if (settings["features_sha256"], settings["models_sha256"]) != (features_hash(), model_hash):
        raise SystemExit("features or models changed since Validation; rerun Validation first")
    models = joblib.load(cfg.PRELAUNCH_MODEL_PATH)
    data = load((split,))
    metrics, _ = evaluate(models, data, (split,), settings["train_hit_rate"])
    metrics["chosen"] = (metrics["model"] == settings["chosen_model"]).astype(int)
    write_csv(round_table(metrics), path)
    write_csv(round_table(curves(models, data, (split,))), folder / f"prelaunch_{split}_deciles.csv")
    print(metrics.round(3).T.to_string())
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final-test", action="store_true",
                        help="score the frozen models on 2024; runs once")
    if parser.parse_args().final_test:
        run_final_test()
    else:
        run_validation()


if __name__ == "__main__":
    main()

"""Do games that disclose AI use become hits as often as games the frozen model scored alike?

Usage (from the project root):
    .venv/Scripts/python.exe -m src.ai_outcomes --year 2024   # exploratory, catalog labels
    .venv/Scripts/python.exe -m src.ai_outcomes --year 2025   # once, after src.blind_2025 --score

The method is the secondary analysis in PREREGISTRATION_2025.md and is the same for both years. This
file and the 2024 result must be committed before the 2025 blind test is scored; the 2025 run checks
that. There is no analysis of 2026 outcomes.

It measures an association with DISCLOSED AI use. Games that do not disclose may use AI as well, and
budget and team size are not observed.
"""

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src import config as cfg
from src.blind_2025 import predictions
from src.calibrate_decide import load_frozen
from src.decision import EPS
from src.prereg import committed_at, name_of, require_blind_record, require_committed
from src.retention_features import wilson, write_csv
from src.train_prelaunch import cluster_weights, interval

YEARS = (2024, 2025)
# Fixed before any hit share by disclosure was looked at. Calibrated chance of a hit, lower edge included.
SCORE_BANDS = (0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20, 0.35, 1)
# The 2025 disclosure flags of the frozen catalog, so that they cannot change before the 2025 run.
FLAGS_2025_SHA256 = "84522e79e49f1fe749cfbbcbe93f1c3cfe47a91e961c348d55323cdd1c6d36d2"
METHOD = "src/ai_outcomes.py"


def paths(year: int) -> tuple:
    folder = cfg.BLIND_DIR if year == cfg.BLIND_YEAR else cfg.APP_DATA_DIR
    return folder / f"ai_outcomes_{year}.csv", folder / f"ai_outcome_bands_{year}.csv"


# ---------------------------------------------------------------- method

def fit_logistic(x: np.ndarray, y: np.ndarray, weights: np.ndarray, block: int = 50) -> np.ndarray:
    """Unpenalised weighted logistic regressions by Newton's method, one per row of `weights`."""
    products = np.einsum("ij,ik->ijk", x, x).reshape(len(x), -1)
    width, fits = x.shape[1], []
    for w in np.array_split(weights, max(1, len(weights) // block)):
        w, beta = w.astype(float), np.zeros((len(w), width))
        for _ in range(50):
            p = expit(beta @ x.T)
            gradient = (w * (y - p)) @ x
            curvature = ((w * p * (1 - p)) @ products).reshape(-1, width, width)
            try:
                step = np.linalg.solve(curvature, gradient[..., None])[..., 0]
            except np.linalg.LinAlgError:
                raise SystemExit("the logistic regression has no unique solution") from None
            beta += step
            if np.abs(step).max() < 1e-9:
                break
        else:
            raise SystemExit("the logistic regression did not converge")
        fits.append(beta)
    return np.concatenate(fits)


def share(values: np.ndarray, weights: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return (weights[:, rows] @ values[rows]) / weights[:, rows].sum(1)


def matched_gap(y, disclosed, band, weights) -> np.ndarray:
    """Gap within each score band, averaged over the bands as the disclosing games are spread."""
    total, used = 0, 0
    for b in np.unique(band):
        with_ai, without = (band == b) & disclosed, (band == b) & ~disclosed
        n, m = weights[:, with_ai].sum(1), weights[:, without].sum(1)
        both = (n > 0) & (m > 0)  # a band without both kinds of game has nothing to compare
        gap = (weights[:, with_ai] @ y[with_ai]) / np.where(both, n, 1) \
            - (weights[:, without] @ y[without]) / np.where(both, m, 1)
        total, used = total + np.where(both, n * gap, 0), used + np.where(both, n, 0)
    return total / used


def analyse(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary, bands) from one row per game: hit, uses_ai, p_calibrated, dev_cluster.

    Games without a hit label or a disclosure flag are left out and counted. Every interval resamples
    whole developers, except those of single score bands (Wilson).
    """
    known = frame["hit"].notna() & frame["uses_ai"].notna()
    left_out, frame = frame[~known], frame[known].reset_index(drop=True)
    y, disclosed = frame["hit"].to_numpy(float), frame["uses_ai"].to_numpy(float) == 1
    p = np.clip(frame["p_calibrated"].to_numpy(float), EPS, 1 - EPS)
    x = np.column_stack([np.ones(len(y)), disclosed, logit(p)])
    band = np.digitize(p, SCORE_BANDS[1:-1])
    draws = cluster_weights(frame["dev_cluster"])

    def measures(weights: np.ndarray) -> dict[str, np.ndarray]:
        actual, other = share(y, weights, disclosed), share(y, weights, ~disclosed)
        beta = fit_logistic(x, y, weights)
        # The disclosing games' own scores, with the disclosure term removed.
        alike = expit(beta[:, [0]] + beta[:, [2]] * x[disclosed, 2])
        w = weights[:, disclosed]
        expected = (w * alike).sum(1) / w.sum(1)
        return {"hit_share_disclosed": actual, "hit_share_undisclosed": other, "raw_gap": actual - other,
                "expected_if_undisclosed": expected, "adjusted_gap": actual - expected,
                "adjusted_odds_ratio": np.exp(beta[:, 1]), "score_slope": beta[:, 2],
                "band_matched_gap": matched_gap(y, disclosed, band, weights)}

    points, resampled = measures(np.ones((1, len(y)))), measures(draws)
    rows = [{"measure": name, "value": points[name][0], "low": low, "high": high}
            for name, (low, high) in ((name, interval(values)) for name, values in resampled.items())]
    rows += [{"measure": name, "value": value} for name, value in (
        ("games_disclosed", disclosed.sum()), ("games_undisclosed", (~disclosed).sum()),
        ("hits_disclosed", y[disclosed].sum()), ("hits_undisclosed", y[~disclosed].sum()),
        ("mean_score_disclosed", p[disclosed].mean()), ("mean_score_undisclosed", p[~disclosed].mean()),
        ("developers", frame["dev_cluster"].nunique()),
        ("left_out_no_flag", left_out["uses_ai"].isna().sum()),
        ("left_out_no_outcome", (left_out["uses_ai"].notna() & left_out["hit"].isna()).sum()))]

    bands = (pd.DataFrame({"band": band, "disclosed": disclosed.astype(int), "hit": y, "p": p})
             .groupby(["band", "disclosed"]).agg(games=("hit", "size"), hits=("hit", "sum"),
                                                 mean_predicted=("p", "mean"), hit_share=("hit", "mean"))
             .reset_index())
    bands.insert(1, "score_from", np.take(SCORE_BANDS, bands["band"]))
    bands.insert(2, "score_to", np.take(SCORE_BANDS, bands["band"] + 1))
    bands["low"], bands["high"] = wilson(bands["hits"], bands["games"])
    return pd.DataFrame(rows), bands.drop(columns="band").astype({"hits": int})


# ---------------------------------------------------------------- inputs and gates

def disclosure(year: int) -> pd.DataFrame:
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql("SELECT appid, uses_ai FROM v_paid_games WHERE release_year = ? ORDER BY appid", con,
                           params=(year,))
    finally:
        con.close()


def flags_sha(flags: pd.DataFrame) -> str:
    """Hash of appid and flag; an unknown flag is written as '-'."""
    flags = flags.sort_values("appid")
    text = "".join(f"{a},{'-' if pd.isna(f) else int(f)}\n" for a, f in zip(flags["appid"], flags["uses_ai"]))
    return hashlib.sha256(text.encode()).hexdigest()


def frame_2024() -> pd.DataFrame:
    """Frozen features and catalog labels, scored by the frozen model. Stops unless the published scores return."""
    load_frozen()  # stops if the model or the features changed
    calibrator = json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))["calibrator"]
    rows = pd.read_parquet(cfg.PRELAUNCH_FEATURES_PATH, filters=[("split", "==", "test")]).reset_index(drop=True)
    frame = predictions(rows, calibrator).assign(hit=rows["reached_hit"].astype(float))
    published = pd.read_csv(cfg.TEST_PREDICTIONS_CSV).set_index("appid").loc[frame["appid"]]
    if (published["hit"].to_numpy() != frame["hit"]).any() or np.abs(
            published["p_calibrated"].to_numpy() - frame["p_calibrated"]).max() > 6e-5:
        raise SystemExit("the published 2024 scores were not reproduced")
    return frame


def require_scored_2025() -> datetime:
    """Refuse 2025 until the blind test is scored, and unless this method was committed before that."""
    if any(p.exists() for p in paths(cfg.BLIND_YEAR)):
        raise SystemExit("2025 AI results already exist: the analysis runs once")
    run, scored = cfg.BLIND_DIR / "scoring_run.json", cfg.BLIND_DIR / "scored_games.csv"
    if not (run.exists() and scored.exists()):
        raise SystemExit("2025 has no outcomes yet: score the blind test first (src.blind_2025 --score)")
    require_blind_record()
    names = [METHOD, *(name_of(p) for p in paths(2024))]
    require_committed(names)
    scored_at = datetime.fromisoformat(json.loads(run.read_text(encoding="utf-8"))["scored_at"])
    late = [n for n in names if committed_at(n) >= scored_at]
    if late:
        raise SystemExit("changed after the blind test was scored, so not pre-committed: " + ", ".join(late))
    return scored_at


def frame_2025() -> pd.DataFrame:
    """The locked predictions with the primary outcome. Games without one stay in, unlabelled."""
    require_scored_2025()
    table = pd.read_csv(cfg.BLIND_PREDICTIONS_PATH)
    scored = pd.read_csv(cfg.BLIND_DIR / "scored_games.csv")[["appid", "hit"]]
    if not set(scored["appid"]) <= set(table["appid"]):
        raise SystemExit("scored_games.csv holds games without a locked prediction")
    return table.merge(scored, on="appid", how="left", validate="one_to_one")


def run(year: int) -> None:
    if year not in YEARS:
        raise SystemExit(f"no outcome analysis for {year}")
    frame = frame_2025() if year == cfg.BLIND_YEAR else frame_2024()
    flags = disclosure(year)
    if year == cfg.BLIND_YEAR and flags_sha(flags) != FLAGS_2025_SHA256:
        raise SystemExit("the 2025 disclosure flags differ from the ones fixed in advance")
    if set(flags["appid"]) != set(frame["appid"]):
        raise SystemExit("steam.db and the predictions hold different games")
    summary, bands = analyse(frame.merge(flags, on="appid", validate="one_to_one"))
    for table, path in zip((summary.round(6), bands.round(6)), paths(year)):
        write_csv(table, path)
        print(table.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, choices=YEARS, required=True)
    run(parser.parse_args().year)


if __name__ == "__main__":
    main()

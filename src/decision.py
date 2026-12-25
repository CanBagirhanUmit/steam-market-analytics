"""Calibration, payoff and explanation maths shared by the pipeline and the Streamlit app.

Needs only numpy, pandas and a fitted scikit-learn pipeline: no SHAP, LightGBM or Train data.
"""

import numpy as np
import pandas as pd
from scipy.special import expit, logit

CALENDAR = ("release_month", "release_weekday")
EPS = 1e-6


def apply_calibrator(calibrator: dict, p) -> np.ndarray:
    """Map raw model probabilities to calibrated ones."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    if "x" in calibrator:  # isotonic: interpolate between the fitted steps
        return np.interp(p, calibrator["x"], calibrator["y"])
    return expit(calibrator["intercept"] + calibrator["slope"] * logit(p))


def break_even(gain: float, loss: float) -> float:
    """Sign when p x gain > (1 - p) x loss. Optimal if the probabilities are calibrated."""
    return loss / (loss + gain)


def game_payoffs(y, signed, gain: float, loss: float) -> np.ndarray:
    """Payoff per game: +gain for a signed hit, -loss for a signed flop, 0 for a pass."""
    return np.where(signed, np.where(np.asarray(y) == 1, gain, -loss), 0.0)


def encode(model, rows: pd.DataFrame) -> np.ndarray:
    """The logistic regression's own inputs, after scaling and one-hot encoding."""
    z = model[0].transform(rows[list(model.feature_names_in_)])
    return z.toarray() if hasattr(z, "toarray") else z


def linear_contributions(model, centre: np.ndarray, rows: pd.DataFrame,
                         calibrator: dict | None = None) -> tuple[pd.DataFrame, float]:
    """Exact SHAP values (log-odds) per raw input, and the base value.

    `centre` is the Train mean of the encoded inputs. With a shift or Platt calibrator, the base
    value plus the contributions gives the calibrated log-odds.
    """
    features, coef = list(model.feature_names_in_), model[-1].coef_[0]
    parts = (encode(model, rows) - centre) * coef
    names = [n.split("__", 1)[1] for n in model[0].get_feature_names_out()]
    owner = np.array([next(f for f in features
                           if n == f or (f in CALENDAR and n.startswith(f"{f}_"))) for n in names])
    values = pd.DataFrame({f: parts[:, owner == f].sum(1) for f in features}, index=rows.index)
    base = float(centre @ coef + model[-1].intercept_[0])
    if calibrator and "slope" in calibrator:
        values, base = values * calibrator["slope"], calibrator["intercept"] + calibrator["slope"] * base
    return values, base

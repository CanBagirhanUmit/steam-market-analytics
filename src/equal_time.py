"""Hit shares by release year when every game gets the same time to collect reviews.

Usage (from the project root, after src.blind_2025 --score):
    .venv/Scripts/python.exe -m src.equal_time

Writes outputs/blind_2025/equal_time_hits.csv (2015-2025) and label_bridge_2024.csv, which compares
the catalog's 2024 labels with the API's. Equal windows fix exposure time only: deleted reviews are
gone, and players' habit of writing reviews may have changed.
"""

import sqlite3

import numpy as np
import pandas as pd

from src import config as cfg
from src.fetch_outcomes import FIRST_LONG, FIRST_SHORT, GROUPS, TOTAL, TOTAL_STEAM, blind_games, outcomes
from src.outcome_sample import load_sample
from src.retention_features import wilson, write_csv
from src.train_prelaunch import weighted_metrics

Z = 1.959964
POOLED = tuple(cfg.OUTCOME_SAMPLE_POOLED)


def yearly_share(sample: pd.DataFrame, frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Stratified hit share per release year, with a 95% interval.

    `frame` holds every game (release_year, stratum) and `sample` the drawn ones with `column`.
    2015-2023 share one rate for each lower stratum, because hits there are too rare per year.
    `high_if_missed` replaces those rates by their upper bounds: zero hits in a sample is not proof.
    Unresolved and unavailable games are left out within their stratum and counted apart.
    """
    if "unavailable" not in sample:
        sample = sample.assign(unavailable=False)

    def cell(rows):
        shared = rows["stratum"].isin(POOLED) & (rows["release_year"] <= cfg.OUTCOME_SAMPLE_YEARS[1])
        return rows["release_year"].astype(str).where(~shared, "shared") + ":" + rows["stratum"]

    frame, sample = frame.assign(cell=cell(frame)), sample.assign(cell=cell(sample))
    size = frame.groupby("cell").size()
    drawn = sample[sample[column].notna()].groupby("cell")[column].agg(["size", "sum"])
    out = []
    for year, rows in frame.groupby("release_year"):
        share = rows.groupby("cell").size() / len(rows)
        n, hits = drawn.loc[share.index, "size"], drawn.loc[share.index, "sum"]
        rate = hits / n
        finite = 1 - n / size[share.index]
        variance = (share**2 * rate * (1 - rate) / (n - 1).clip(lower=1) * finite).sum()
        total, half = (share * rate).sum(), Z * np.sqrt(variance)
        low_stratum = share.index.str.endswith(tuple(f":{s}" for s in POOLED)) & (finite > 0)
        upper = np.where(low_stratum, wilson(hits, n)[1], rate)
        picked = sample[sample["release_year"] == year]
        out.append({"release_year": year, "games": len(rows), "sampled": len(picked),
                    "unresolved": int((picked[column].isna() & ~picked["unavailable"]).sum()),
                    "unavailable": int((picked[column].isna() & picked["unavailable"]).sum()), "hit_share": total,
                    "low": max(0.0, total - half), "high": total + half,
                    "high_if_missed": max(total + half, (share * upper).sum())})
    return pd.DataFrame(out)


def bridge(sample: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """2024 under both label sources, weighted back to every 2024 game."""
    table = sample.merge(predictions, on="appid", validate="one_to_one")
    rows = []
    for column, name in ((None, "catalog"), (f"hit_{TOTAL}", "API, all purchases"),
                         (f"hit_{TOTAL_STEAM}", "API, Steam purchases")):
        known = table if column is None else table[table[column].notna()]
        y = known["hit"] if column is None else known[column]
        w, p = known["weight"].to_numpy(), known["p_calibrated"]
        ranking = weighted_metrics(y, p, w[None, :])
        rows.append({"label": name, "games_sampled": len(known), "hit_rate": np.average(y, weights=w),
                     "mean_predicted": np.average(p, weights=w), "pr_auc": ranking["pr_auc"][0],
                     "roc_auc": ranking["roc_auc"][0],
                     "agrees_with_catalog": np.average(y == known["hit"], weights=w),
                     "catalog_hits_confirmed": np.average(y[known["hit"] == 1], weights=w[known["hit"] == 1])})
    return pd.DataFrame(rows)


def main() -> None:
    if not (cfg.BLIND_DIR / "pass_marks.csv").exists():
        raise SystemExit("score the blind test first: these tables reveal the 2025 hit share")
    sample, frame = load_sample()
    late = sample["release_year"] == 2024
    con = sqlite3.connect(f"{cfg.OUTCOMES_DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        parts = [outcomes(con, sample[~late], GROUPS["2015-2023"]), outcomes(con, sample[late], GROUPS["2024"])]
        blind = blind_games().assign(release_year=cfg.BLIND_YEAR, stratum="all", weight=1.0)
        parts.append(outcomes(con, blind, GROUPS["2025"]))
    finally:
        con.close()
    drawn, everything = pd.concat(parts, ignore_index=True), pd.concat([frame, blind], ignore_index=True)
    tables = [yearly_share(drawn, everything, f"hit_{series}").assign(window_days=days)
              for series, days in ((FIRST_LONG, cfg.OUTCOME_LONG_DAYS), (FIRST_SHORT, cfg.OUTCOME_SHORT_DAYS))]
    trend = pd.concat(tables, ignore_index=True)
    linked = bridge(parts[1], pd.read_csv(cfg.TEST_PREDICTIONS_CSV))
    write_csv(trend.round(5), cfg.BLIND_DIR / "equal_time_hits.csv")
    write_csv(linked.round(5), cfg.BLIND_DIR / "label_bridge_2024.csv")
    print(trend.round(4).to_string(index=False))
    print(linked.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Pick the Session 2 API cohort from steam.db and store it in steam_api.db.

Usage (from the project root, after src.build_warehouse):
    .venv/Scripts/python.exe -m src.select_cohort

The draw is deterministic, so rerunning it gives the same cohort and never touches
API results that were already fetched.
"""

import sqlite3

import numpy as np
import pandas as pd

from src import config as cfg

FRAME_SQL = """
SELECT g.appid, g.name, g.release_date, g.release_year, g.list_price_est,
       g.achievements_count AS catalog_achievements, g.total_reviews, g.positive_share,
       m.negative_raw AS catalog_negative
FROM v_outcome_games g JOIN app_metrics m USING (appid)
WHERE g.is_early_access_now = 0
  AND g.total_reviews >= :min_reviews
  AND g.achievements_count BETWEEN :min_ach AND :max_ach
  AND g.list_price_est < :max_price
ORDER BY g.appid
"""
STRATA = ["price_tier", "review_tier"]
CELLS = STRATA + ["era"]
MIN_PER_STRATUM = 20


def load_frame(con) -> pd.DataFrame:
    frame = pd.read_sql(FRAME_SQL, con, params={
        "min_reviews": cfg.COHORT_MIN_REVIEWS, "min_ach": cfg.COHORT_MIN_ACHIEVEMENTS,
        "max_ach": cfg.COHORT_MAX_ACHIEVEMENTS, "max_price": cfg.PLACEHOLDER_PRICE_MIN})
    frame["price_tier"] = pd.cut(
        frame["list_price_est"], [0, 10, 20, 30, 50, np.inf], right=False,
        labels=["1: under $10", "2: $10-19.99", "3: $20-29.99", "4: $30-49.99", "5: $50-99.99"],
    ).astype(str)
    frame["review_tier"] = pd.cut(
        frame["total_reviews"], [0, 500, 5000, np.inf], right=False,
        labels=["1: 100-499", "2: 500-4999", "3: 5000+"]).astype(str)
    frame["era"] = pd.cut(frame["release_year"], [0, 2014, 2019, 2100],
                          labels=["pre-2015", "2015-2019", "2020-2024"]).astype(str)
    frame["price_flag"] = frame["list_price_est"].round(2).isin(cfg.SUSPICIOUS_PRICES).astype(int)
    return frame


def allocate(sizes: pd.Series, total: int, scores: pd.Series, floor: int) -> pd.Series:
    """Split `total` across groups in proportion to `scores`, within [floor, size]."""
    low = sizes.clip(upper=floor)
    if low.sum() > total or sizes.sum() < total:
        raise ValueError("allocation is infeasible")
    result = low.copy()
    while result.sum() < total:
        # Give the next slot to the open group furthest below its proportional share.
        gap = (scores / (result + 0.5)).where(result < sizes, -np.inf)
        result[gap.idxmax()] += 1
    return result


def draw(frame: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    frame = frame.assign(draw_key=rng.random(len(frame)))
    strata = frame.groupby(STRATA).size()
    # Square-root allocation: rare premium/blockbuster strata stay large enough to describe.
    targets = allocate(strata, cfg.COHORT_SIZE, np.sqrt(strata), MIN_PER_STRATUM)
    picks = []
    for stratum, group in frame.groupby(STRATA):
        eras = group.groupby("era").size()
        quota = allocate(eras, int(targets[stratum]), eras.astype(float), 1)
        for era, members in group.groupby("era"):
            chosen = members.nsmallest(int(quota[era]), "draw_key").copy()
            chosen["sample_weight"] = len(members) / len(chosen)
            picks.append(chosen)
    cohort = pd.concat(picks).sort_values("draw_key").reset_index(drop=True)

    # A simple random subset keeps relative sampling weights valid among eligible games.
    eligible = cohort[(cohort["release_date"] >= cfg.REVIEW_SUBSET_MIN_RELEASE)
                      & (cohort["catalog_negative"] >= cfg.REVIEW_SUBSET_MIN_NEGATIVE)]
    subset = eligible.sample(cfg.REVIEW_SUBSET_SIZE, random_state=cfg.RANDOM_SEED).index
    cohort["in_review_subset"] = cohort.index.isin(subset).astype(int)
    smoke = cohort[cohort["in_review_subset"] == 1].index[:cfg.SMOKE_GAMES]
    cohort["in_smoke"] = cohort.index.isin(smoke).astype(int)
    print(f"review subset: {len(subset)} of {len(eligible)} eligible cohort games")
    return cohort.drop(columns="draw_key")


def main() -> None:
    if not cfg.DB_PATH.exists():
        raise SystemExit("steam.db not found; run src.build_warehouse first")
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        frame = load_frame(con)
    finally:
        con.close()
    cohort = draw(frame)

    assert len(cohort) == cfg.COHORT_SIZE and cohort["appid"].is_unique
    assert cohort.notna().all().all(), "nulls in cohort"
    assert cohort["release_date"].max() <= cfg.OUTCOME_CUTOFF
    assert cohort["list_price_est"].max() < cfg.PLACEHOLDER_PRICE_MIN
    assert np.isclose(cohort["sample_weight"].sum(), len(frame)), "weights must sum to the frame"

    api = sqlite3.connect(cfg.API_DB_PATH)
    try:
        cohort.to_sql("cohort", api, if_exists="replace", index=False)
        api.commit()
    finally:
        api.close()
    print(f"sampling frame: {len(frame):,} games; cohort: {len(cohort)}; "
          f"smoke games: {cohort['in_smoke'].sum()}; "
          f"suspicious-price flags: {cohort['price_flag'].sum()}")
    print(cohort.pivot_table(index="price_tier", columns="review_tier", values="appid",
                             aggfunc="count", margins=True).to_string())
    print(cohort["era"].value_counts().to_string())


if __name__ == "__main__":
    main()

"""Export the tag and AI-supply tables behind the Market page. steam.db is opened read-only.

Usage (from the project root, after src.build_warehouse and src.prelaunch_features):
    .venv/Scripts/python.exe -m src.market_additions

The point estimates come from sql/market_tags.sql. This module adds 95% intervals by resampling whole
developers, and stops if its own point estimates differ from the SQL. Tags never reach the model.
"""

import re
import sqlite3

import numpy as np
import pandas as pd
from scipy import sparse

from src import config as cfg
from src.build_warehouse import Audit
from src.retention_features import print_audit, write_csv
from src.train_prelaunch import cluster_weights

SQL_TAGS = cfg.ROOT / "sql" / "market_tags.sql"
SQL_AI = cfg.ROOT / "sql" / "market_ai.sql"
TAGS_CSV = cfg.APP_DATA_DIR / "market_tags.csv"
AI_SUPPLY_CSV = cfg.APP_DATA_DIR / "ai_supply.csv"

# src/config.py is locked by the 2025 predictions, so these live here.
FIRST_YEAR, LAST_YEAR = 2015, 2024
# Games had 10 tags on average until 2019 and 17 from 2021, so growth over a longer period would
# mostly show that games carry more tags.
GROWTH_FROM = 2021
MIN_TAG_GAMES = 300
FULL_TAGS = 20
TAG_PARAMS = {"first_year": FIRST_YEAR, "last_year": LAST_YEAR, "growth_from": GROWTH_FROM,
              "min_games": MIN_TAG_GAMES, "min_tags": 1}
AI_PARAMS = {"first_date": "2024-01-01", "provisional_from": "2026-10-01"}


def queries(path) -> dict[str, str]:
    parts = re.split(r"^-- name: (\w+)\s*$", path.read_text(encoding="utf-8"), flags=re.M)
    return dict(zip(parts[1::2], (p.strip().rstrip(";") for p in parts[2::2])))


def open_read_only() -> sqlite3.Connection:
    return sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)


def read(con, sql: str, params: dict) -> pd.DataFrame:
    used = {k: v for k, v in params.items() if f":{k}" in sql}
    return pd.read_sql(sql, con, params=used)


def tag_estimates(games: pd.DataFrame, links: pd.DataFrame, weights: np.ndarray, tags: list[str],
                  growth: tuple[int, int] | None = None) -> pd.DataFrame:
    """Hits of each tag divided by the hits expected from the other tagged games of the same years.

    `games`: appid, release_year, reached_hit, one row per tagged game. `weights`: one bootstrap draw
    per row, one game per column. `growth`: two years; adds the change in a tag's share of games.
    """
    column = pd.Series(range(len(tags)), index=tags)
    links = links[links["appid"].isin(games["appid"]) & links["tag"].isin(tags)]
    row = pd.Series(range(len(games)), index=games["appid"].to_numpy())
    has_tag = sparse.csr_matrix(
        (np.ones(len(links)), (row[links["appid"]].to_numpy(), column[links["tag"]].to_numpy())),
        shape=(len(games), len(tags)))
    y, years = games["reached_hit"].to_numpy(float), games["release_year"].to_numpy()

    def totals(w: np.ndarray) -> tuple:
        """Observed hits, expected hits and growth, per draw and tag."""
        observed, expected, share = 0, 0, {}
        for year in np.unique(years):
            rows = np.flatnonzero(years == year)
            block, tagged = w[:, rows].astype(float), has_tag[rows]
            n, hits = (tagged.T @ block.T).T, (tagged.T @ (block * y[rows]).T).T
            all_n, all_hits = block.sum(1)[:, None], (block @ y[rows])[:, None]
            others = all_n - n
            rate = np.divide(all_hits - hits, others, out=np.zeros_like(hits), where=others > 0)
            observed, expected = observed + hits, expected + n * rate
            share[year] = n / all_n
        with np.errstate(divide="ignore", invalid="ignore"):
            grown = share[growth[1]] / share[growth[0]] if growth else None
            return observed, expected, observed / expected, grown

    observed, expected, ratio, grown = totals(np.ones((1, len(games))))
    _, _, ratio_draws, grown_draws = totals(weights)
    low, high = np.nanquantile(ratio_draws, [0.025, 0.975], axis=0)
    out = pd.DataFrame({"tag": tags, "games": np.asarray(has_tag.sum(0)).ravel().astype(int),
                        "hits": observed[0].astype(int), "expected_hits": expected[0],
                        "relative": ratio[0], "relative_low": low, "relative_high": high})
    if growth:
        low, high = np.nanquantile(grown_draws, [0.025, 0.975], axis=0)
        out = out.assign(growth=grown[0], growth_low=low, growth_high=high)
    return out


def market_tags(con, audit: Audit) -> pd.DataFrame:
    sql = queries(SQL_TAGS)
    games, links = read(con, sql["tag_games"], TAG_PARAMS), read(con, sql["tag_links"], TAG_PARAMS)
    developers = pd.read_parquet(cfg.PRELAUNCH_FEATURES_PATH, columns=["appid", "dev_cluster"])
    clusters = games["appid"].map(developers.set_index("appid")["dev_cluster"])
    audit.check("tags", "games_without_developer", clusters.notna().all(), clusters.isna().sum(),
                f"{len(games):,} games")
    audit.check("tags", "years", games["release_year"].between(FIRST_YEAR, LAST_YEAR).all(),
                games["release_year"].max(), "last year used; 2025 is never read")
    weights, tags = cluster_weights(clusters), sorted(links["tag"].unique())
    main = tag_estimates(games, links, weights, tags, (GROWTH_FROM, LAST_YEAR))
    full = (games["n_tags"] >= FULL_TAGS).to_numpy()
    check = tag_estimates(games[full].reset_index(drop=True), links, weights[:, full], tags)
    audit.info("tags", "tags", len(tags), f"{MIN_TAG_GAMES}+ games, generic tags and genre names left out")
    audit.info("tags", "games_with_20_tags", full.sum(), f"of {len(games):,} tagged games")

    points = {}
    for name, table, minimum in (("all", main, 1), ("full", check, FULL_TAGS)):
        points[name] = read(con, sql["tag_summary"], TAG_PARAMS | {"min_tags": minimum}).set_index("tag").loc[tags]
        gap = np.abs(points[name][["games", "hits", "expected_hits"]].to_numpy()
                     - table[["games", "hits", "expected_hits"]].to_numpy()).max()
        audit.check("tags", f"sql_gap_{name}", gap < 1e-6, gap, "SQL against Python point estimates")
    supply = points["all"]
    gap = np.abs(supply["share_to"] / supply["share_from"] - main.set_index("tag")["growth"]).max()
    audit.check("tags", "sql_gap_growth", gap < 1e-9, gap)
    main["games_2021"], main["games_2024"] = supply["games_from"].to_numpy(), supply["games_to"].to_numpy()
    main["hit_share"], main["expected_share"] = main["hits"] / main["games"], main["expected_hits"] / main["games"]
    extra = check[["games", "relative", "relative_low", "relative_high"]].add_suffix("_20")
    return pd.concat([main, extra], axis=1)[[
        "tag", "games", "games_2021", "games_2024", "growth", "growth_low", "growth_high", "hits", "hit_share",
        "expected_share", "relative", "relative_low", "relative_high", *extra.columns]]


def main() -> None:
    audit, con = Audit(), open_read_only()
    try:
        tags = market_tags(con, audit)
        supply = read(con, queries(SQL_AI)["ai_supply"], AI_PARAMS)
    finally:
        con.close()
    audit.check("ai", "quarters", len(supply) == 12, len(supply), "2024-Q1 to 2026-Q4")
    audit.check("ai", "provisional_quarters", supply["provisional"].sum() == 1, supply["provisional"].sum())
    print_audit(audit)  # stops before anything is written if a check failed
    write_csv(tags.round(4), TAGS_CSV)
    write_csv(supply, AI_SUPPLY_CSV)


if __name__ == "__main__":
    main()

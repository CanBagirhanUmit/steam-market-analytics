"""Build the pre-launch feature table: data/processed/prelaunch_features.parquet.

Usage (from the project root, after src.build_warehouse):
    .venv/Scripts/python.exe -m src.prelaunch_features

One row per paid game released 2015-2024. Model inputs are cfg.PRELAUNCH_FEATURES only; the
other columns are identifiers, the outcome, or ablation inputs (prefix "abl_").
"""

import sqlite3

import numpy as np
import pandas as pd

from src import config as cfg
from src.build_warehouse import Audit
from src.retention_features import print_audit

META = ["appid", "name", "release_date", "release_jd", "release_year", "split", "dev_cluster",
        "review_status", "reviews_all_games", "reached_hit"]
ROLES = {"developer": "dev", "publisher": "pub"}


def load_tables() -> dict[str, pd.DataFrame]:
    """Everything the features need. Checks alter these frames to prove past-only behaviour."""
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        def read(sql):
            return pd.read_sql(sql, con)

        return {
            "games": read(
                "SELECT g.appid, g.name, g.release_date, g.release_jd, g.release_year, "
                "g.release_month, g.release_weekday, g.mac, g.linux, g.list_price_est, "
                "g.is_early_access_now, m.review_status, m.reached_hit, "
                "COALESCE(m.total_reviews, m.recommendations) AS reviews_all_games "
                "FROM v_paid_games g JOIN app_metrics m USING (appid) ORDER BY g.appid"),
            "companies": read("SELECT appid, company_id, role FROM app_companies"),
            "genres": read("SELECT appid, genre AS label FROM app_genres JOIN genres USING (genre_id)"),
            "categories": read("SELECT appid, category AS label FROM app_categories "
                               "JOIN categories USING (category_id)"),
            "languages": read("SELECT appid, COUNT(*) AS n_languages, "
                              "SUM(full_audio) AS n_audio_languages FROM app_languages GROUP BY appid"),
        }
    finally:
        con.close()


def cumulative(days: pd.Series, values: pd.Series):
    """Function giving the total of `values` over all rows dated on or before a day."""
    daily = values.groupby(days).sum().sort_index()
    index, totals = daily.index.to_numpy(), np.concatenate([[0], daily.cumsum().to_numpy()])
    return lambda day: totals[np.searchsorted(index, day, side="right")]


def crowding(games: pd.DataFrame) -> pd.DataFrame:
    """Competitor counts relative to the average pace of the previous 365 days (1 = typical)."""
    day = games["release_jd"].to_numpy()
    released = cumulative(games["release_jd"], pd.Series(1, index=games.index))
    pace = (released(day - 1) - released(day - 1 - cfg.MARKET_WINDOW_DAYS)) / cfg.MARKET_WINDOW_DAYS
    pace = np.where(pace > 0, pace, np.nan)
    span = cfg.CROWDING_DAYS
    return pd.DataFrame({
        "crowding_same_day": (released(day) - released(day - 1) - 1) / pace,
        "crowding_prior_14d": (released(day - 1) - released(day - 1 - span)) / (pace * span),
        "abl_crowding_next_14d": (released(day + span) - released(day)) / (pace * span),
    }, index=games["appid"])


def studio_history(games: pd.DataFrame, companies: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Track record from games released at least `lag` (>= 1) days before the target.

    With several studios on a game, the strongest value counts. The hit rate is shrunk towards
    the market rate of the same past period and divided by it, so 1 = no evidence either way.
    """
    if lag < 1:
        raise ValueError("lag must be at least 1 day")
    links = companies.merge(games[["appid", "release_jd", "reached_hit"]], on="appid")
    links["hit"] = links["reached_hit"].fillna(0)
    links = links.sort_values("release_jd", kind="stable")
    keys = ["company_id", "role"]
    grouped = links.groupby(keys)
    links["games"], links["hits"] = grouped.cumcount() + 1, grouped["hit"].cumsum()
    past = links.drop_duplicates([*keys, "release_jd"], keep="last")[
        [*keys, "release_jd", "games", "hits"]].rename(columns={"release_jd": "known_jd"})
    target = links[["appid", *keys, "release_jd"]].copy()
    target["known_jd"] = target["release_jd"] - lag
    out = pd.merge_asof(target, past, on="known_jd", by=keys).fillna({"games": 0, "hits": 0})

    known = games[games["reached_hit"].notna()]
    n = cumulative(known["release_jd"], pd.Series(1, index=known.index))
    h = cumulative(known["release_jd"], known["reached_hit"])
    end = out["known_jd"].to_numpy()
    start = end - cfg.MARKET_WINDOW_DAYS
    market = (h(end) - h(start)) / np.maximum(n(end) - n(start), 1)
    market = np.where(market > 0, market, np.nan)  # only before Steam had any games
    k = cfg.HISTORY_PRIOR_GAMES
    out["vs_market"] = ((out["hits"] + k * market) / (out["games"] + k) / market)
    wide = out.groupby(["appid", "role"])[["games", "hits", "vs_market"]].max().unstack("role")
    names = {"games": "prior_games", "hits": "prior_hits", "vs_market": "hit_rate_vs_market"}
    wide.columns = [f"{ROLES[role]}_{names[value]}" for value, role in wide.columns]
    return wide


def flags(links: pd.DataFrame, mapping: dict, index: pd.Index) -> pd.DataFrame:
    out = {}
    for column, labels in mapping.items():
        labels = (labels,) if isinstance(labels, str) else labels
        out[column] = index.isin(links.loc[links["label"].isin(labels), "appid"]).astype("int8")
    return pd.DataFrame(out, index=index)


def build(tables: dict[str, pd.DataFrame], splits: dict | None = None) -> pd.DataFrame:
    """`splits` defaults to cfg.PRELAUNCH_SPLITS. Adding a later year never changes earlier rows."""
    games = tables["games"]
    out = games.set_index("appid", drop=False).rename_axis(None)
    parts = [crowding(games), studio_history(games, tables["companies"], cfg.HISTORY_LAG_DAYS)]
    parts += [studio_history(games, tables["companies"], lag).add_prefix(f"abl_lag{lag}_")
              for lag in cfg.HISTORY_LAG_ABLATIONS]
    parts += [flags(tables["genres"], cfg.PRELAUNCH_GENRES, out.index),
              flags(tables["categories"], cfg.PRELAUNCH_MODES, out.index),
              tables["languages"].set_index("appid").clip(upper=cfg.MAX_LANGUAGES).add_prefix("abl_")]
    out = out.join(parts)
    out["abl_early_access"] = out["is_early_access_now"]

    developers = tables["companies"].query("role == 'developer'").groupby("appid")["company_id"].min()
    out["dev_cluster"] = out["appid"].map(developers).fillna(-out["appid"]).astype("int64")
    out["split"] = None
    for split, (first, last) in (splits or cfg.PRELAUNCH_SPLITS).items():
        out.loc[out["release_year"].between(first, last), "split"] = split
    out = out[out["split"].notna()].copy()

    # No listed studio or language: a zero count, and no evidence about the hit rate.
    counts = [c for c in out if c.endswith(("prior_games", "prior_hits"))]
    rates = [c for c in out if c.endswith("hit_rate_vs_market")]
    out[counts] = out[counts].fillna(0)
    out[rates] = out[rates].fillna(1)
    languages = ["abl_n_languages", "abl_n_audio_languages"]
    out[languages] = out[languages].fillna(0)

    # $100+ is mostly placeholder listings, possibly set after launch: use the Train median, no flag.
    real = out["list_price_est"] < cfg.PLACEHOLDER_PRICE_MIN
    median = out.loc[real & (out["split"] == "train"), "list_price_est"].median()
    out["list_price"] = out["list_price_est"].where(real, median)
    out["abl_list_price_raw"] = out["list_price_est"]

    # The joins turn whole numbers into floats; restore them so exports show clean ids.
    whole = [c for c in out.select_dtypes("float") if not c.startswith("abl_list_price")
             and (out[c] % 1 == 0).all()]
    out[whole] = out[whole].astype("int64")
    ablations = [c for c in out if c.startswith("abl_")]
    return (out[[*META, *cfg.PRELAUNCH_FEATURES, *ablations]]
            .sort_values(["release_jd", "appid"]).reset_index(drop=True))


def main() -> None:
    table = build(load_tables())
    audit = Audit()
    audit.check("features", "duplicate_appids", table["appid"].is_unique, table["appid"].duplicated().sum())
    nulls = int(table.drop(columns="name").isna().sum().sum())
    audit.check("features", "nulls", nulls == 0, nulls)
    for split, rows in table.groupby("split"):
        audit.info("rows", split, len(rows), f"{rows['release_date'].min()} to {rows['release_date'].max()}")
    print_audit(audit)
    table.to_parquet(cfg.PRELAUNCH_FEATURES_PATH, index=False)
    print(table[list(cfg.PRELAUNCH_FEATURES)].describe().T.round(3).to_string())
    print(f"[OK] {len(table):,} games x {len(cfg.PRELAUNCH_FEATURES)} features -> "
          f"{cfg.PRELAUNCH_FEATURES_PATH.relative_to(cfg.ROOT)}")


if __name__ == "__main__":
    main()

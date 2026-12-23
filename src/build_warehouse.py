"""Build data/processed/steam.db from the raw Steam catalog (full rebuild).

Usage (from the project root):
    .venv/Scripts/python.exe -m src.build_warehouse
"""

import os
import re
import sqlite3
import unicodedata

import numpy as np
import pandas as pd

from src import config as cfg

COLUMNS = [
    "AppID", "Name", "Release date", "Estimated owners", "Peak CCU", "Required age",
    "Price", "Discount", "DLC count", "Supported languages", "Full audio languages",
    "Windows", "Mac", "Linux", "Metacritic score", "User score", "Positive", "Negative",
    "Achievements", "Recommendations", "Average playtime forever",
    "Median playtime forever", "Developers", "Publishers", "Categories", "Genres",
    "Tags", "Initial price", "Discount percent", "Last updated", "Uses AI",
]

NON_GAME_NAME = r"\b(?:playtest|demo|soundtrack|ost|dedicated server|sdk|artbook)\b"
SOFTWARE_GENRES = {
    "Utilities", "Design & Illustration", "Animation & Modeling", "Video Production",
    "Audio Production", "Software Training", "Web Publishing", "Photo Editing",
    "Accounting", "Game Development",
}
PLAYABLE_GENRES = {
    "Action", "Adventure", "Casual", "RPG", "Strategy", "Simulation", "Racing",
    "Sports", "Massively Multiplayer",
}

# A comma-separated piece that is only a legal suffix belongs to the name before it.
LEGAL_SUFFIX = re.compile(
    r"(?:inc|incorporated|ltd|llc|l\.l\.c|llp|lp|co|corp|corporation|limited|gmbh|"
    r"s\.?a|s\.?l|s\.?r\.?l|s\.?r\.?o|a\.?s|b\.?v|pty|plc|co\.?,?\s*ltd|pty\.?\s*ltd)\.?",
    re.IGNORECASE,
)
PLACEHOLDER_COMPANIES = {"none", "nan", "null", "n/a", "na", "-", "."}

SCHEMA = """
CREATE TABLE apps (
    appid INTEGER PRIMARY KEY,
    name TEXT,
    release_date TEXT NOT NULL,
    release_jd INTEGER NOT NULL,          -- whole-day number for window frames
    release_year INTEGER NOT NULL,
    release_month INTEGER NOT NULL,
    release_weekday INTEGER NOT NULL,     -- 0 = Monday
    is_early_access_now INTEGER NOT NULL, -- current flag; graduated games are 0
    is_free_to_play_genre INTEGER NOT NULL,
    windows INTEGER, mac INTEGER, linux INTEGER,
    required_age INTEGER, dlc_count INTEGER, achievements_count INTEGER,
    uses_ai INTEGER,
    last_updated TEXT,
    exclusion_reason TEXT                 -- NULL = in the paid-game analysis set
);
CREATE TABLE app_pricing (
    appid INTEGER PRIMARY KEY REFERENCES apps(appid),
    price_current REAL NOT NULL,
    discount_pct REAL,                    -- NULL when the raw value is unusable
    list_price_est REAL NOT NULL,         -- estimated CURRENT list price, not launch price
    price_source TEXT NOT NULL
);
-- POST-LAUNCH FIELDS ONLY. Never join this table into pre-launch features.
CREATE TABLE app_metrics (
    appid INTEGER PRIMARY KEY REFERENCES apps(appid),
    positive_raw INTEGER NOT NULL,
    negative_raw INTEGER NOT NULL,
    recommendations INTEGER NOT NULL,
    review_status TEXT NOT NULL,
    total_reviews INTEGER,                -- NULL unless observed or likely_true_zero
    positive_share REAL,
    reached_hit INTEGER,                  -- NULL only when unknown (coverage_gap)
    peak_ccu INTEGER,
    owners_low INTEGER, owners_high INTEGER,
    avg_playtime_min INTEGER, median_playtime_min INTEGER,
    metacritic_score INTEGER, user_score INTEGER
);
CREATE TABLE genres (genre_id INTEGER PRIMARY KEY, genre TEXT UNIQUE NOT NULL);
CREATE TABLE tags (tag_id INTEGER PRIMARY KEY, tag TEXT UNIQUE NOT NULL);
CREATE TABLE categories (category_id INTEGER PRIMARY KEY, category TEXT UNIQUE NOT NULL);
CREATE TABLE languages (language_id INTEGER PRIMARY KEY, language TEXT UNIQUE NOT NULL);
CREATE TABLE companies (
    company_id INTEGER PRIMARY KEY, company_key TEXT UNIQUE NOT NULL, company TEXT NOT NULL
);
CREATE TABLE app_genres (
    appid INTEGER NOT NULL REFERENCES apps(appid),
    genre_id INTEGER NOT NULL REFERENCES genres(genre_id),
    PRIMARY KEY (appid, genre_id)
) WITHOUT ROWID;
CREATE TABLE app_tags (
    appid INTEGER NOT NULL REFERENCES apps(appid),
    tag_id INTEGER NOT NULL REFERENCES tags(tag_id),
    PRIMARY KEY (appid, tag_id)
) WITHOUT ROWID;
CREATE TABLE app_categories (
    appid INTEGER NOT NULL REFERENCES apps(appid),
    category_id INTEGER NOT NULL REFERENCES categories(category_id),
    PRIMARY KEY (appid, category_id)
) WITHOUT ROWID;
CREATE TABLE app_languages (
    appid INTEGER NOT NULL REFERENCES apps(appid),
    language_id INTEGER NOT NULL REFERENCES languages(language_id),
    full_audio INTEGER NOT NULL,
    PRIMARY KEY (appid, language_id)
) WITHOUT ROWID;
CREATE TABLE app_companies (
    appid INTEGER NOT NULL REFERENCES apps(appid),
    company_id INTEGER NOT NULL REFERENCES companies(company_id),
    role TEXT NOT NULL CHECK (role IN ('developer', 'publisher')),
    PRIMARY KEY (appid, company_id, role)
) WITHOUT ROWID;
CREATE TABLE dq_audit (
    check_id INTEGER PRIMARY KEY, section TEXT NOT NULL, metric TEXT NOT NULL,
    value REAL, status TEXT NOT NULL CHECK (status IN ('info', 'pass', 'fail')), note TEXT
);
"""

INDEXES_AND_VIEWS = f"""
CREATE INDEX ix_apps_jd ON apps(release_jd);
CREATE INDEX ix_app_genres_genre ON app_genres(genre_id);
CREATE INDEX ix_app_tags_tag ON app_tags(tag_id);
CREATE INDEX ix_app_companies_company ON app_companies(company_id, role);
CREATE VIEW v_paid_games AS
    SELECT a.*, p.price_current, p.discount_pct, p.list_price_est, p.price_source
    FROM apps a JOIN app_pricing p USING (appid)
    WHERE a.exclusion_reason IS NULL;
CREATE VIEW v_outcome_games AS
    SELECT g.*, m.review_status, m.total_reviews, m.positive_share, m.reached_hit,
           m.recommendations,
           -- Every game kept: published count if known, else the recommendations
           -- floor, else 0 (recommendations = 0 means roughly under 100 reviews).
           COALESCE(m.total_reviews, m.recommendations) AS reviews_all_games
    FROM v_paid_games g JOIN app_metrics m USING (appid)
    WHERE g.release_date <= '{cfg.OUTCOME_CUTOFF}';
-- Other paid games released within 14 days, split so Session 4 can choose what
-- counts as known before launch.
CREATE VIEW v_launch_crowding AS
    WITH daily AS (
        SELECT release_jd, COUNT(*) AS n FROM v_paid_games GROUP BY release_jd
    ), windows AS (
        SELECT release_jd,
               n - 1 AS same_day,
               COALESCE(SUM(n) OVER (ORDER BY release_jd
                   RANGE BETWEEN 14 PRECEDING AND 1 PRECEDING), 0) AS prior_14d,
               COALESCE(SUM(n) OVER (ORDER BY release_jd
                   RANGE BETWEEN 1 FOLLOWING AND 14 FOLLOWING), 0) AS next_14d
        FROM daily
    )
    SELECT g.appid, w.same_day, w.prior_14d, w.next_14d,
           w.same_day + w.prior_14d + w.next_14d AS competitors_28d
    FROM v_paid_games g JOIN windows w USING (release_jd);
-- Track record from paid games released strictly BEFORE each game's date.
-- Hit status itself is a snapshot value, not the value known at that date.
CREATE VIEW v_studio_history AS
    SELECT c.appid, c.company_id, c.role,
           COUNT(*) OVER past AS prior_games,
           COALESCE(SUM(m.reached_hit) OVER past, 0) AS prior_hits
    FROM app_companies c
    JOIN v_paid_games g USING (appid)
    JOIN app_metrics m USING (appid)
    WINDOW past AS (PARTITION BY c.company_id, c.role ORDER BY g.release_jd
                    RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING);
"""


class Audit:
    def __init__(self):
        self.rows = []

    def info(self, section, metric, value, note=""):
        self.rows.append((section, metric, float(value), "info", note))

    def check(self, section, metric, ok, value, note=""):
        self.rows.append((section, metric, float(value), "pass" if ok else "fail", note))

    @property
    def failures(self):
        return [r for r in self.rows if r[3] == "fail"]


def load_raw() -> pd.DataFrame:
    # keep_default_na=False: some games and studios are literally named "None" or "nan".
    return pd.read_csv(
        cfg.RAW_CSV, usecols=COLUMNS, low_memory=False, keep_default_na=False, na_values=[""]
    )


def split_list(value) -> list[str]:
    if not isinstance(value, str):
        return []
    return list(dict.fromkeys(x.strip() for x in value.split(",") if x.strip()))


def parse_languages(value) -> list[str]:
    if not isinstance(value, str):
        return []
    # Not ast.literal_eval: the raw lists contain broken quoting (K'iche).
    parts = (x.strip().strip("'\"").strip() for x in value.strip().strip("[]").split(","))
    return list(dict.fromkeys(x for x in parts if x))


def split_companies(value) -> list[str]:
    names: list[str] = []
    for piece in split_list_keep_dupes(value):
        if names and LEGAL_SUFFIX.fullmatch(piece):
            names[-1] = f"{names[-1]}, {piece}"
        else:
            names.append(piece)
    return names


def split_list_keep_dupes(value) -> list[str]:
    if not isinstance(value, str):
        return []
    return [x.strip() for x in value.split(",") if x.strip()]


def company_key(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).casefold()
    return re.sub(r"[\s.,]+", "", text) or text


def price_repair(raw: pd.DataFrame, audit: Audit) -> pd.DataFrame:
    """Estimate the current list price; never divides unless 0 < discount < 100."""
    price = pd.to_numeric(raw["Price"], errors="coerce")
    disc = pd.to_numeric(raw["Discount"], errors="coerce")
    initial = pd.to_numeric(raw["Initial price"], errors="coerce")

    non_numeric = disc.isna() & raw["Discount"].notna()
    out_of_range = disc.notna() & ((disc < 0) | (disc >= 100))
    disc_ok = disc.where(~out_of_range)

    list_price = price.copy()
    source = pd.Series("price_no_discount", index=raw.index)
    source[disc_ok.isna()] = "price_discount_unusable"
    source[price == 0] = "zero_price"

    use_initial = (price > 0) & initial.notna() & (initial >= price)
    list_price[use_initial] = initial[use_initial]
    source[use_initial] = "initial_price"

    rebuild = (price > 0) & ~use_initial & disc_ok.gt(0)
    keep = 1 - disc_ok[rebuild] / 100
    p = price[rebuild]
    estimate = p / keep
    # Steam truncates or rounds to the cent, so the true list price lies in [low, high].
    low, high = (p - 0.005) / keep, (p + 0.01) / keep
    grid = ((estimate + 0.01) * 2).round() / 2 - 0.01  # nearest x.49 / x.99
    snapped = (grid >= low - 1e-9) & (grid <= high + 1e-9)
    list_price[rebuild] = estimate.where(~snapped, grid).round(2)
    source[rebuild] = np.where(snapped, "rebuilt_snapped", "rebuilt_unsnapped")

    audit.info("price", "discount_non_numeric", non_numeric.sum(), "raw text such as 'None'")
    audit.info("price", "discount_ge_100", (disc >= 100).sum(), "not used as a divisor")
    audit.info("price", "discount_negative", (disc < 0).sum(), "not used as a divisor")
    audit.info("price", "discount_raw_null", raw["Discount"].isna().sum())
    audit.info("price", "discount_unusable_paid", (disc_ok.isna() & (price > 0)).sum(),
               "paid apps; fall back to initial price or current price")
    audit.info("price", "initial_price_below_price", (initial < price).sum())
    audit.info("price", "paid_over_100_usd", (price > 100).sum(), "kept; often placeholder prices")
    for name, count in source.value_counts().items():
        audit.info("price", f"source_{name}", count)
    valid = np.isfinite(list_price) & (list_price >= price - 0.011)
    audit.check("price", "list_price_invalid", valid.all(), (~valid).sum(),
                "non-finite, or below current price")

    return pd.DataFrame({
        "appid": raw["AppID"], "price_current": price, "discount_pct": disc_ok,
        "list_price_est": list_price, "price_source": source,
    })


def classify_reviews(raw: pd.DataFrame, dates: pd.Series) -> pd.Series:
    """Separate scrape-missing zeros from zeros that may be real flops."""
    total = raw["Positive"] + raw["Negative"]
    zero = total == 0
    recs = raw["Recommendations"] > 0
    late = dates > cfg.REVIEW_COVERAGE_END
    return pd.Series(np.select(
        [~zero, zero & recs, zero & late, zero & raw["Tags"].isna()],
        ["observed", "missing_confirmed", "coverage_gap", "potential_true_zero"],
        default="likely_true_zero",
    ), index=raw.index)


def exclusion_reasons(raw: pd.DataFrame, dates: pd.Series) -> pd.Series:
    genre_sets = raw["Genres"].map(lambda v: set(split_list(v)))
    software_only = genre_sets.map(
        lambda g: bool(g & SOFTWARE_GENRES) and not g & PLAYABLE_GENRES
    )
    reason = np.select(
        [
            raw["Name"].isna(), raw["Genres"].isna(), raw["Developers"].isna(),
            raw["Name"].fillna("").str.contains(NON_GAME_NAME, case=False, regex=True),
            software_only, dates > cfg.SNAPSHOT_DATE, raw["Price"] <= 0,
        ],
        ["missing_name", "missing_genres", "missing_developer", "non_game_name",
         "software_only", "after_snapshot", "zero_price"],
        default="",
    )
    return pd.Series(reason, index=raw.index).replace("", None)


def bridge(raw: pd.DataFrame, column: str, parser=split_list) -> pd.DataFrame:
    lists = raw[column].map(parser)
    out = pd.DataFrame({"appid": raw["AppID"], "value": lists}).explode("value")
    return out.dropna().drop_duplicates()


def write_dimension(con, links, table, bridge_table, id_col, name_col, extra=()):
    names = sorted(links["value"].unique())
    ids = {n: i for i, n in enumerate(names, 1)}
    con.executemany(f"INSERT INTO {table} VALUES (?, ?)", [(i, n) for n, i in ids.items()])
    out = links.assign(**{id_col: links["value"].map(ids)})[["appid", id_col, *extra]]
    out.to_sql(bridge_table, con, if_exists="append", index=False)


def build_companies(raw: pd.DataFrame, con, audit: Audit) -> None:
    frames, naive = [], set()
    for column, role in [("Developers", "developer"), ("Publishers", "publisher")]:
        frames.append(bridge(raw, column, split_companies).assign(role=role))
        naive |= set(bridge(raw, column)["value"])
    links = pd.concat(frames, ignore_index=True)
    placeholder = links["value"].str.casefold().isin(PLACEHOLDER_COMPANIES)
    audit.info("companies", "placeholder_links_dropped", placeholder.sum(),
               "names like 'None' would pool unrelated studios")
    links = links[~placeholder].copy()
    links["key"] = links["value"].map(company_key)

    counts = links.groupby(["key", "value"]).size().reset_index(name="n")
    display = (counts.sort_values(["key", "n", "value"], ascending=[True, False, True])
               .drop_duplicates("key"))
    ids = {k: i for i, k in enumerate(display["key"], 1)}
    con.executemany("INSERT INTO companies VALUES (?, ?, ?)",
                    [(ids[k], k, v) for k, v in zip(display["key"], display["value"])])
    links["company_id"] = links["key"].map(ids)
    (links[["appid", "company_id", "role"]].drop_duplicates()
     .to_sql("app_companies", con, if_exists="append", index=False))

    audit.info("companies", "names_naive_comma_split", len(naive))
    audit.info("companies", "companies_final", len(ids), "suffixes rejoined, spelling variants merged")
    orphan = display["value"].map(lambda v: bool(LEGAL_SUFFIX.fullmatch(v))).sum()
    audit.info("companies", "suffix_only_companies_left", orphan)


def build_tables(raw: pd.DataFrame, con, audit: Audit) -> None:
    dates = pd.to_datetime(raw["Release date"], format="%b %d, %Y")  # raises on new formats
    iso = dates.dt.strftime("%Y-%m-%d")
    genres = raw["Genres"].map(split_list)
    ai = raw["Uses AI"].astype("string").str.lower().map({"true": 1, "false": 0})

    apps = pd.DataFrame({
        "appid": raw["AppID"], "name": raw["Name"], "release_date": iso,
        "release_jd": (dates - pd.Timestamp("1970-01-01")).dt.days,
        "release_year": dates.dt.year, "release_month": dates.dt.month,
        "release_weekday": dates.dt.day_of_week,
        "is_early_access_now": genres.map(lambda g: int("Early Access" in g)),
        "is_free_to_play_genre": genres.map(lambda g: int("Free To Play" in g)),
        "windows": raw["Windows"].astype(int), "mac": raw["Mac"].astype(int),
        "linux": raw["Linux"].astype(int), "required_age": raw["Required age"],
        "dlc_count": raw["DLC count"], "achievements_count": raw["Achievements"],
        "uses_ai": ai, "last_updated": raw["Last updated"],
        "exclusion_reason": exclusion_reasons(raw, dates),
    })
    apps.to_sql("apps", con, if_exists="append", index=False)
    price_repair(raw, audit).to_sql("app_pricing", con, if_exists="append", index=False)

    status = classify_reviews(raw, dates)
    total = raw["Positive"] + raw["Negative"]
    known = status.isin(["observed", "likely_true_zero"])
    # recommendations is only published above 100 reviews, so 0 means "small game".
    hit = np.where(status == "observed", total >= cfg.HIT_REVIEWS,
                   raw["Recommendations"] >= cfg.HIT_REVIEWS).astype(float)
    owners = raw["Estimated owners"].str.split(" - ", expand=True).astype("int64")
    metrics = pd.DataFrame({
        "appid": raw["AppID"], "positive_raw": raw["Positive"], "negative_raw": raw["Negative"],
        "recommendations": raw["Recommendations"], "review_status": status,
        "total_reviews": total.where(known),
        "positive_share": (raw["Positive"] / total.where(total > 0)),
        "reached_hit": pd.Series(hit, index=raw.index).where(status != "coverage_gap"),
        "peak_ccu": raw["Peak CCU"], "owners_low": owners[0], "owners_high": owners[1],
        "avg_playtime_min": raw["Average playtime forever"],
        "median_playtime_min": raw["Median playtime forever"],
        "metacritic_score": raw["Metacritic score"].replace(0, np.nan),
        "user_score": raw["User score"].replace(0, np.nan),
    })
    metrics.to_sql("app_metrics", con, if_exists="append", index=False)

    write_dimension(con, bridge(raw, "Genres"), "genres", "app_genres", "genre_id", "genre")
    write_dimension(con, bridge(raw, "Tags"), "tags", "app_tags", "tag_id", "tag")
    write_dimension(con, bridge(raw, "Categories"), "categories", "app_categories",
                    "category_id", "category")
    langs = bridge(raw, "Supported languages", parse_languages)
    audio = bridge(raw, "Full audio languages", parse_languages).assign(full_audio=1)
    langs = langs.merge(audio, on=["appid", "value"], how="left")
    langs["full_audio"] = langs["full_audio"].fillna(0).astype(int)
    write_dimension(con, langs, "languages", "app_languages", "language_id", "language",
                    extra=["full_audio"])
    build_companies(raw, con, audit)


def audit_database(con, raw_rows: int, audit: Audit) -> None:
    one = lambda sql: con.execute(sql).fetchone()[0]

    for table in ("apps", "app_pricing", "app_metrics"):
        n = one(f"SELECT COUNT(*) FROM {table}")
        audit.check("rows", f"{table}_rows", n == raw_rows, n, f"raw rows = {raw_rows}")
    orphans = len(con.execute("PRAGMA foreign_key_check").fetchall())
    audit.check("rows", "orphan_foreign_keys", orphans == 0, orphans)

    excluded = 0
    for reason, n in con.execute(
        "SELECT exclusion_reason, COUNT(*) FROM apps WHERE exclusion_reason IS NOT NULL "
        "GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall():
        excluded += n
        audit.info("scope", f"excluded_{reason}", n, "first matching reason")
    paid = one("SELECT COUNT(*) FROM v_paid_games")
    audit.check("scope", "paid_games", paid + excluded == raw_rows, paid, "paid + excluded = raw")
    audit.info("scope", "outcome_games", one("SELECT COUNT(*) FROM v_outcome_games"),
               f"paid games released by {cfg.OUTCOME_CUTOFF}")
    audit.info("scope", "same_name_and_date_duplicates", one(
        "SELECT COALESCE(SUM(c - 1), 0) FROM (SELECT COUNT(*) c FROM v_paid_games "
        "GROUP BY name, release_date HAVING c > 1)"), "kept; distinct appids")

    for scope, where in [
        ("paid_to_2025_05", f"release_date <= '{cfg.REVIEW_COVERAGE_END}'"),
        ("outcome_scope", f"release_date <= '{cfg.OUTCOME_CUTOFF}'"),
    ]:
        base = (f"SELECT COUNT(*) FROM v_paid_games g JOIN app_metrics m USING (appid) "
                f"WHERE g.{where}")
        for status in ("observed", "missing_confirmed", "potential_true_zero", "likely_true_zero"):
            audit.info("reviews", f"{scope}__{status}", one(f"{base} AND review_status = '{status}'"))
        audit.info("reviews", f"{scope}__zero_reviews_no_tags__recs_gt_0", one(
            f"{base} AND review_status = 'missing_confirmed' "
            "AND NOT EXISTS (SELECT 1 FROM app_tags t WHERE t.appid = g.appid)"),
            "scrape-missing part of the no-tag zeros")
    audit.info("reviews", "paid_after_2025_05__coverage_gap", one(
        "SELECT COUNT(*) FROM v_paid_games JOIN app_metrics USING (appid) "
        "WHERE review_status = 'coverage_gap'"), "outcome unknown; reached_hit is NULL")
    audit.info("reviews", "hits_without_recommendations_share", one(
        f"SELECT AVG(recommendations = 0) FROM v_outcome_games "
        f"WHERE review_status = 'observed' AND total_reviews >= {cfg.HIT_REVIEWS}"),
        "error rate of reading recommendations = 0 as 'not a hit'")
    bad = one("SELECT COUNT(*) FROM v_outcome_games WHERE reached_hit IS NULL")
    audit.check("reviews", "outcome_games_without_hit_label", bad == 0, bad,
                "0 = no game dropped, so no survivorship filter")

    for q, share in con.execute(
        "SELECT release_year || '-Q' || ((release_month + 2) / 3), "
        "AVG(positive_raw + negative_raw = 0) FROM v_paid_games JOIN app_metrics USING (appid) "
        "WHERE release_date >= '2024-07-01' GROUP BY 1 ORDER BY 1"
    ).fetchall():
        audit.info("coverage", f"zero_review_share_{q}", round(share, 4))
    for column in ("name", "uses_ai", "last_updated"):
        audit.info("nulls", f"apps_{column}_null", one(
            f"SELECT COUNT(*) FROM apps WHERE {column} IS NULL"))
    for table in ("app_tags", "app_languages", "app_companies"):
        audit.info("nulls", f"paid_games_without_{table}", one(
            f"SELECT COUNT(*) FROM v_paid_games g WHERE NOT EXISTS "
            f"(SELECT 1 FROM {table} x WHERE x.appid = g.appid)"))


def main() -> None:
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cfg.DB_PATH.with_suffix(".tmp.db")
    tmp.unlink(missing_ok=True)
    raw = load_raw()
    audit = Audit()
    dupes = raw["AppID"].duplicated().sum()
    audit.check("rows", "duplicate_appids", dupes == 0, dupes)

    con = sqlite3.connect(tmp)
    try:
        con.executescript(SCHEMA)
        build_tables(raw, con, audit)
        con.executescript(INDEXES_AND_VIEWS)
        audit_database(con, len(raw), audit)
        con.executemany(
            "INSERT INTO dq_audit (section, metric, value, status, note) VALUES (?, ?, ?, ?, ?)",
            audit.rows)
        con.commit()
        con.execute("ANALYZE")
        con.commit()
    finally:
        con.close()

    for section, metric, value, status, note in audit.rows:
        print(f"[{status:4}] {section:9} {metric:58} {value:>12,.10g}  {note}")
    if audit.failures:
        raise SystemExit(f"{len(audit.failures)} audit check(s) failed; steam.db not replaced ({tmp})")
    os.replace(tmp, cfg.DB_PATH)
    print(f"[OK] {cfg.DB_PATH} ({cfg.DB_PATH.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

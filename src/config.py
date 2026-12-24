"""Central paths, seed and analysis constants."""

from pathlib import Path

RANDOM_SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "games.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
DB_PATH = PROCESSED_DIR / "steam.db"
SQL_KPIS = ROOT / "sql" / "market_kpis.sql"
APP_DATA_DIR = ROOT / "outputs" / "app_data"

# Newest "Last updated" value in the raw file.
SNAPSHOT_DATE = "2026-12-20"
# Review counts are almost entirely absent for releases after this date.
REVIEW_COVERAGE_END = "2025-05-31"
# Review-based KPIs stop here so every game had ~5 months to collect reviews.
OUTCOME_CUTOFF = "2024-12-31"

MIN_REVIEWS_FOR_SENTIMENT = 10
HIT_REVIEWS = 500
# ASSUMPTION, not a measurement: owners per review ("Boxleiter" heuristic).
# Session 3 calibrates it against official disclosures.
SALES_PER_REVIEW_ASSUMPTION = 30

MAX_APP_DATA_BYTES = 1_000_000

# --- Session 2: Steam API enrichment -----------------------------------------
API_DB_PATH = PROCESSED_DIR / "steam_api.db"  # separate file: warehouse rebuilds never touch it
FEATURES_PATH = PROCESSED_DIR / "retention_features.parquet"
FIGURES_DIR = ROOT / "outputs" / "figures"
SMOKE_DIR = PROCESSED_DIR / "smoke"           # smoke-test results never reach outputs/
SMOKE_GAMES = 20

ACHIEVEMENTS_URL = ("https://api.steampowered.com/ISteamUserStats/"
                    "GetGlobalAchievementPercentagesForApp/v2/")
REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
REQUEST_INTERVAL_S = 0.8                      # minimum gap between request starts

COHORT_SIZE = 800
REVIEW_SUBSET_SIZE = 300
COHORT_MIN_REVIEWS = 100
COHORT_MIN_ACHIEVEMENTS = 10
COHORT_MAX_ACHIEVEMENTS = 500                 # above this: mostly achievement spam
PLACEHOLDER_PRICE_MIN = 100                   # $100+ is dominated by $199.99 listings
SUSPICIOUS_PRICES = (54.99,)                  # flagged in exports, not excluded
# First-year review windows need reviews to exist at launch, so older games are left out.
REVIEW_SUBSET_MIN_RELEASE = "2014-01-01"
REVIEW_SUBSET_MIN_NEGATIVE = 50               # catalog count, used only to pick candidates

FIRST_YEAR_DAYS = 365
EARLY_PLAYTIME_HOURS = 2                      # Steam's standard refund playtime limit
MIN_NEGATIVE_FOR_PROXY = 30

CYBERPUNK_APPID = 1091500
CYBERPUNK_FIRST_MONTH = "2020-12-01"
CYBERPUNK_LAST_MONTH = "2026-11-01"           # last complete month; fixed for reproducibility
CYBERPUNK_DAILY_START = "2020-12-10"
CYBERPUNK_DAILY_DAYS = 28

# --- Session 3: official sales calibration and Cyberpunk case study -------------
EXTERNAL_DIR = ROOT / "data" / "external"     # verified by hand; never written by code
GROUND_TRUTH_CSV = EXTERNAL_DIR / "aaa_ground_truth_sales.csv"
CDPR_CSV = EXTERNAL_DIR / "cdpr_cyberpunk_quarterly.csv"
PURCHASE_STEAM, PURCHASE_ALL = 0, 1           # GetAppReviews purchase_type (checked 2026-12-24)
ASOF_REVIEWS_START = "2005-01-01"             # before any Steam review: "since release"

MHW_APPID = 582010
# Capcom's headline figure without the Iceborne Master Edition bundle (30.80M with it).
MHW_UNITS_EXCL_MASTER_EDITION = 22.50
WEAK_MATCH_APPIDS = (45760, 2356560)          # Ultra Street Fighter IV, Monster Hunter Stories

EVENT_WINDOW_DAYS = 28                        # days before the first and from the last anchor
# Events closer together than the window are analysed as one: (first anchor, last anchor).
CYBERPUNK_EVENTS = {
    "Patch 1.5": ("2022-02-15", "2022-02-15"),
    "Patch 1.6 + Edgerunners": ("2022-09-06", "2022-09-13"),
    "Update 2.0 + Phantom Liberty": ("2023-09-21", "2023-09-26"),
}
# CDPR suspended sales in Russia and Belarus on this day (current report no. 6/2022). It falls
# inside the Patch 1.5 window, so that window is also reported split at this date.
SALES_HALT_DATE = "2022-03-03"
SALES_HALT_EVENT = "Patch 1.5"
SPIKE_LANGUAGES = ("schinese", "russian", "english")
LAUNCH_MECHANICAL_DAYS = 4                    # few players could have passed 2 hours yet

# Every Session 2 metric is measured after launch, so none may be a Session 4 input.
SESSION4_FORBIDDEN_FEATURES = (
    "n_achievements", "activation_pct", "median_rel", "q25_rel", "rarest_pct", "decay_slope",
    "archetype_id", "archetype", "neg_reviews_y1", "pos_reviews_y1", "neg_lt2h_y1",
    "pos_lt2h_y1", "neg_lt2h_share", "neg_lt2h_low", "neg_lt2h_high", "pos_lt2h_share",
    "total_reviews", "positive_share",
)

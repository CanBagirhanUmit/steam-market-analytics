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
INDIE_OOD_CSV = EXTERNAL_DIR / "indie_ood_milestones.csv"  # stress test only, never fitted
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

# --- Session 4: pre-launch traction model ---------------------------------------
PRELAUNCH_FEATURES_PATH = PROCESSED_DIR / "prelaunch_features.parquet"
MODELS_DIR = ROOT / "outputs" / "models"
PRELAUNCH_MODEL_PATH = MODELS_DIR / "prelaunch_models.joblib"
PRELAUNCH_SETTINGS_PATH = MODELS_DIR / "prelaunch_settings.json"
MAX_OUTPUTS_BYTES = 5_000_000                 # everything under outputs/

# Release years, inclusive. Earlier games only feed studio history.
PRELAUNCH_SPLITS = {"train": (2015, 2021), "val_a": (2022, 2022), "val_b": (2023, 2023),
                    "test": (2024, 2024)}
PRELAUNCH_TARGET = "reached_hit"              # HIT_REVIEWS+ reviews: a traction proxy, not sales
TARGET_SENSITIVITY_REVIEWS = (250, 1000)

HISTORY_LAG_DAYS = 365                        # a prior game counts only once it is this old
HISTORY_LAG_ABLATIONS = (1, 180)              # 1 = any strictly earlier game
HISTORY_PRIOR_GAMES = 5                       # smoothing strength, in games at the market rate
MARKET_WINDOW_DAYS = 365
CROWDING_DAYS = 14
MAX_LANGUAGES = 30                            # Steam lists about 30; larger counts are filler

PRELAUNCH_GENRES = {
    "genre_action": "Action", "genre_adventure": "Adventure", "genre_casual": "Casual",
    "genre_indie": "Indie", "genre_mmo": "Massively Multiplayer", "genre_racing": "Racing",
    "genre_rpg": "RPG", "genre_simulation": "Simulation", "genre_sports": "Sports",
    "genre_strategy": "Strategy",
}
PRELAUNCH_MODES = {                           # the only store categories allowed as inputs
    "mode_single_player": ("Single-player",), "mode_multi_player": ("Multi-player",),
    "mode_pvp": ("PvP",), "mode_online_pvp": ("Online PvP",),
    "mode_coop": ("Co-op",), "mode_online_coop": ("Online Co-op",),
    "mode_split_screen": ("Shared/Split Screen",),
    "mode_vr": ("VR Only", "VR Supported"), "mode_vr_only": ("VR Only",),
}
# Allowlist, grouped the way permutation importance shuffles them.
PRELAUNCH_FEATURE_GROUPS = {
    "Price": ("list_price",),
    "Genres": tuple(PRELAUNCH_GENRES),
    "Play modes": tuple(PRELAUNCH_MODES),
    "Platforms": ("mac", "linux"),            # nearly every game supports Windows
    "Release calendar": ("release_month", "release_weekday"),
    "Launch crowding": ("crowding_same_day", "crowding_prior_14d"),
    "Developer history": ("dev_prior_games", "dev_prior_hits", "dev_hit_rate_vs_market"),
    "Publisher history": ("pub_prior_games", "pub_prior_hits", "pub_hit_rate_vs_market"),
}
PRELAUNCH_FEATURES = tuple(f for g in PRELAUNCH_FEATURE_GROUPS.values() for f in g)
# Never inputs of the main model: post-launch, user-generated or snapshot-only columns.
PRELAUNCH_FORBIDDEN_FEATURES = SESSION4_FORBIDDEN_FEATURES + (
    "positive_raw", "negative_raw", "recommendations", "review_status", "reached_hit",
    "reviews_all_games", "peak_ccu", "owners_low", "owners_high", "avg_playtime_min",
    "median_playtime_min", "metacritic_score", "user_score", "achievements_count", "dlc_count",
    "price_current", "discount_pct", "price_source", "last_updated", "uses_ai", "required_age",
    "is_early_access_now", "is_free_to_play_genre", "n_tags", "trading_cards",
    "crowding_next_14d", "release_year", "list_price_raw",
    # Today's store values: a game that sells well may add translations after launch.
    "n_languages", "n_audio_languages",
)

LGBM_SEARCH_TRIALS = 40
LGBM_MAX_TREES = 1500
LGBM_EARLY_STOPPING = 75
ABLATION_SEEDS = 5                            # predictions averaged over this many seeds
PRELAUNCH_BOOTSTRAPS = 1000
PERMUTATION_REPEATS = 20

# --- Session 5: calibration and the publisher decision --------------------------
DECISION_ARTIFACT_PATH = MODELS_DIR / "decision_artifact.joblib"
DECISION_SETTINGS_PATH = MODELS_DIR / "decision_settings.json"  # the lock for the final test
CALIBRATION_FOLDS = 5                         # cross-fitting on 2023, grouped by developer
CALIBRATION_DEFAULT = "intercept_shift"       # kept unless another method is clearly better

# ASSUMPTIONS, not measurements. The question: sign this game for a fixed stake, or pass ($0)?
DEAL_STAKE_USD = 50_000                       # lost in full on a flop: $0 recoup
STEAM_NET_SHARE = 0.70                        # after Valve's standard 30% cut
REALISED_PRICE_SHARE = 0.60                   # after discounts, refunds, tax and regional prices
PUBLISHER_SHARE = 0.50
THRESHOLD_GRID = tuple(i / 100 for i in range(1, 100))
GAIN_LOSS_RATIOS = (0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10)
CASES_PER_TYPE = 3

# --- Session 6: Streamlit app ------------------------------------------------------
# The headline model alone: prelaunch_models.joblib cannot be loaded without LightGBM.
APP_MODEL_PATH = MODELS_DIR / "app_model.joblib"
VALIDATION_PREDICTIONS_CSV = APP_DATA_DIR / "decision_validation_predictions.csv"
TEST_PREDICTIONS_CSV = APP_DATA_DIR / "test_predictions.csv"

# --- v1.1: 2025 blind test and equal-time outcomes -----------------------------------
# The rules are in PREREGISTRATION_2025.md. Nothing here may change once predictions are committed.
PREREGISTRATION_PATH = ROOT / "PREREGISTRATION_2025.md"
BLIND_SPLIT = "blind_2025"
BLIND_YEAR = 2025
BLIND_GAMES = 18_257                          # paid 2025 releases in the frozen catalog
BLIND_FEATURES_PATH = PROCESSED_DIR / "blind_2025_features.parquet"
BLIND_DIR = ROOT / "outputs" / "blind_2025"   # apart from app_data: the 2024 files stay untouched
BLIND_PREDICTIONS_PATH = BLIND_DIR / "predictions.csv"
BLIND_LOCK_PATH = BLIND_DIR / "predictions_lock.json"
# The last 2025 releases complete their 365 days on 2026-12-31; two days of margin.
BLIND_DOWNLOAD_FROM = "2027-01-02"
BLIND_MIN_LIFT = 5.0                          # pass marks, fixed before any 2025 prediction
BLIND_CALIBRATION_RANGE = (0.8, 1.25)         # mean prediction / actual hit rate
BLIND_MAX_UNRESOLVED = 0.005                  # above this share of games, no scoring

OUTCOMES_DB_PATH = PROCESSED_DIR / "outcomes_api.db"      # steam_api.db stays as it is
OUTCOMES_PILOT_PATH = PROCESSED_DIR / "outcomes_pilot.json"
OUTCOME_LONG_DAYS, OUTCOME_SHORT_DAYS = 365, 90
OUTCOME_EARLY_DAYS = 1                        # Steam gives a date without an hour or time zone
FAST_REQUEST_INTERVAL_S = 0.5                 # only after a clean pilot; any error ends it
PILOT_REQUESTS = 200

# A game that Steam no longer answers for is "unavailable", never a zero. One empty answer is not enough.
STORE_URL = "https://store.steampowered.com/api/appdetails"
STORE_REQUEST_INTERVAL_S = 1.6                # the store is commonly reported to allow 200 requests per 5 minutes
UNAVAILABLE_MIN_PASSES = 2                    # separate passes with an empty answer
UNAVAILABLE_MIN_HOURS = 20                    # between the first and the last: a rerun on the next day
BLIND_UNAVAILABLE_FLAG = 0.01                 # above this share, the bounds go next to every claim

# Games sampled per stratum of catalog evidence (most reviews or recommendations). None = all.
OUTCOME_STRATA = {"200+": 200, "100-199": 100, "1-99": 1, "0": 0}  # lower bounds
OUTCOME_SAMPLE_YEARS = (2015, 2023)
OUTCOME_SAMPLE_PER_YEAR = {"200+": 400, "100-199": 100}
OUTCOME_SAMPLE_POOLED = {"1-99": 600, "0": 300}
OUTCOME_SAMPLE_2024 = {"200+": None, "100-199": None, "1-99": 400, "0": 200}
OUTCOME_SAMPLE_SHA256 = "4d7be86b9df9e61f8edcb72d3fbc38dffd3cbb21d5e2a8e213a064b50d3af45f"

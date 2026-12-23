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

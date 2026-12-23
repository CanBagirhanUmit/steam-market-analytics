"""Run sql/market_kpis.sql, verify the leakage-sensitive views, export compact CSVs.

Usage (from the project root, after src.build_warehouse):
    .venv/Scripts/python.exe -m src.run_kpis
"""

import re
import sqlite3

import pandas as pd

from src import config as cfg
from src.build_warehouse import Audit

PARAMS = {
    "min_reviews": cfg.MIN_REVIEWS_FOR_SENTIMENT,
    "sales_per_review": cfg.SALES_PER_REVIEW_ASSUMPTION,
}
SAMPLE_SIZE = 300


def load_queries() -> dict[str, str]:
    parts = re.split(r"^-- name: (\w+)\s*$", cfg.SQL_KPIS.read_text(encoding="utf-8"), flags=re.M)
    return dict(zip(parts[1::2], (p.strip().rstrip(";") for p in parts[2::2])))


def verify_studio_history(con, audit: Audit) -> None:
    """Recompute the history independently in pandas for sampled companies."""
    links = pd.read_sql(
        "SELECT c.appid, c.company_id, c.role, g.release_date, m.reached_hit "
        "FROM app_companies c JOIN v_paid_games g USING (appid) JOIN app_metrics m USING (appid)",
        con)
    view = pd.read_sql("SELECT * FROM v_studio_history", con)
    sizes = links.groupby("company_id").size()
    sample = sizes[sizes >= 3].sample(SAMPLE_SIZE, random_state=cfg.RANDOM_SEED).index
    rows = []
    for (company, role), group in links[links["company_id"].isin(sample)].groupby(
            ["company_id", "role"]):
        for game in group.itertuples():
            past = group[group["release_date"] < game.release_date]
            rows.append((game.appid, company, role, len(past), past["reached_hit"].sum()))
    expected = pd.DataFrame(rows, columns=["appid", "company_id", "role", "games", "hits"])
    merged = expected.merge(view, on=["appid", "company_id", "role"], how="left")
    wrong = ((merged["games"] != merged["prior_games"])
             | (merged["hits"] != merged["prior_hits"])).sum()
    audit.check("kpi", "studio_history_lookahead_mismatches", wrong == 0, wrong,
                f"{len(merged)} rows recomputed from strictly earlier dates")


def verify_crowding(con, audit: Audit) -> None:
    games = pd.read_sql("SELECT appid, release_date FROM v_paid_games", con,
                        parse_dates=["release_date"])
    view = pd.read_sql("SELECT * FROM v_launch_crowding", con).set_index("appid")
    wrong = 0
    for game in games.sample(SAMPLE_SIZE, random_state=cfg.RANDOM_SEED).itertuples():
        gap = (games["release_date"] - game.release_date).dt.days
        wrong += view.at[game.appid, "competitors_28d"] != (gap.abs() <= 14).sum() - 1
    audit.check("kpi", "crowding_window_mismatches", wrong == 0, wrong,
                f"{SAMPLE_SIZE} games recomputed in pandas")


def main() -> None:
    if not cfg.DB_PATH.exists():
        raise SystemExit("steam.db not found; run src.build_warehouse first")
    cfg.APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(cfg.DB_PATH)
    audit = Audit()
    try:
        tables = {}
        for name, sql in load_queries().items():
            tables[name] = pd.read_sql(sql, con, params=PARAMS)
            audit.check("kpi", f"{name}_rows", len(tables[name]) > 0, len(tables[name]))
        verify_studio_history(con, audit)
        verify_crowding(con, audit)

        by_year = tables["kpi_yearly_market"]["paid_releases"].sum()
        paid = con.execute("SELECT COUNT(*) FROM v_paid_games").fetchone()[0]
        audit.check("kpi", "yearly_releases_sum", by_year == paid, by_year, f"paid games = {paid}")

        con.execute("DELETE FROM dq_audit WHERE section = 'kpi'")
        con.executemany(
            "INSERT INTO dq_audit (section, metric, value, status, note) VALUES (?, ?, ?, ?, ?)",
            audit.rows)
        con.commit()
        tables["dq_audit"] = pd.read_sql(
            "SELECT section, metric, value, status, note FROM dq_audit ORDER BY check_id", con)
    finally:
        con.close()

    for section, metric, value, status, note in audit.rows:
        print(f"[{status:4}] {metric:42} {value:>10,.10g}  {note}")
    if audit.failures:
        raise SystemExit(f"{len(audit.failures)} KPI check(s) failed; nothing exported")

    total = 0
    for name, table in tables.items():
        path = cfg.APP_DATA_DIR / f"{name}.csv"
        table.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        total += path.stat().st_size
        print(f"  {path.name:32} {len(table):>5} rows {path.stat().st_size:>8,} bytes")
    print(f"[OK] exports total {total:,} bytes")
    if total > cfg.MAX_APP_DATA_BYTES:
        raise SystemExit(f"exports exceed {cfg.MAX_APP_DATA_BYTES:,} bytes")


if __name__ == "__main__":
    main()

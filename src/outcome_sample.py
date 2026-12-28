"""Choose which 2015-2024 games get equal-time review counts. 2025 is never sampled.

Usage (from the project root, after src.build_warehouse):
    .venv/Scripts/python.exe -m src.outcome_sample    # prints the design; writes nothing

Strata use what the catalog already shows: the larger of its review and recommendation counts.
Games with few or no recorded reviews are sampled too, because a missing count is not a zero.
"""

import hashlib
import sqlite3

import numpy as np
import pandas as pd

from src import config as cfg

COLUMNS = ["appid", "release_date", "release_year", "stratum", "weight"]


def load_frame() -> pd.DataFrame:
    """Every paid game released 2015-2024, with its stratum."""
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        frame = pd.read_sql(
            "SELECT g.appid, g.release_date, g.release_year, "
            "MAX(m.positive_raw + m.negative_raw, m.recommendations) AS evidence "
            "FROM v_paid_games g JOIN app_metrics m USING (appid) "
            "WHERE g.release_year BETWEEN ? AND 2024 ORDER BY g.appid", con,
            params=(cfg.OUTCOME_SAMPLE_YEARS[0],))
    finally:
        con.close()
    return frame.assign(stratum=stratum_of(frame["evidence"]))


def stratum_of(evidence: pd.Series) -> np.ndarray:
    names, floors = zip(*cfg.OUTCOME_STRATA.items())
    return np.select([evidence >= floor for floor in floors], names, default="")


def order_key(appid: int) -> str:
    """A fixed random order that does not depend on any library's random generator."""
    return hashlib.sha256(f"{cfg.RANDOM_SEED}:{appid}".encode()).hexdigest()


def draw(frame: pd.DataFrame) -> pd.DataFrame:
    """The sample, with weight = games in the cell / games sampled from it.

    2015-2023: the two upper strata are drawn per year, the two lower ones over all years.
    2024: its own cells, complete where the design says None.
    """
    frame = frame.assign(key=frame["appid"].map(order_key)).sort_values("key")
    early = frame[frame["release_year"].between(*cfg.OUTCOME_SAMPLE_YEARS)]
    late = frame[frame["release_year"] == 2024]
    cells = [(rows, cfg.OUTCOME_SAMPLE_PER_YEAR[stratum])
             for (_, stratum), rows in early.groupby(["release_year", "stratum"])
             if stratum in cfg.OUTCOME_SAMPLE_PER_YEAR]
    cells += [(early[early["stratum"] == s], n) for s, n in cfg.OUTCOME_SAMPLE_POOLED.items()]
    cells += [(late[late["stratum"] == s], n) for s, n in cfg.OUTCOME_SAMPLE_2024.items()]
    drawn = []
    for rows, n in cells:
        picked = rows if n is None else rows.head(n)
        if len(picked):
            drawn.append(picked.assign(weight=len(rows) / len(picked)))
    return pd.concat(drawn).sort_values("key")[COLUMNS].reset_index(drop=True)


def sample_sha(sample: pd.DataFrame) -> str:
    rows = sample.sort_values("appid")
    text = "".join(f"{a},{s}\n" for a, s in zip(rows["appid"], rows["stratum"]))
    return hashlib.sha256(text.encode()).hexdigest()


def load_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sample, frame). Stops if the sample is not the pre-registered one."""
    frame = load_frame()
    sample = draw(frame)
    if sample_sha(sample) != cfg.OUTCOME_SAMPLE_SHA256:
        raise SystemExit("the sample differs from the pre-registered one: steam.db or the design changed")
    return sample, frame


def main() -> None:
    frame = load_frame()
    sample = draw(frame)
    sample["period"] = np.where(sample["release_year"] < 2024, "2015-2023", "2024")
    frame["period"] = np.where(frame["release_year"] < 2024, "2015-2023", "2024")
    table = pd.DataFrame({"games": frame.groupby(["period", "stratum"]).size(),
                          "sampled": sample.groupby(["period", "stratum"]).size()})
    print(table.to_string())
    print(f"{len(sample):,} games sampled; sha256 {sample_sha(sample)}")
    if sample_sha(sample) != cfg.OUTCOME_SAMPLE_SHA256:
        raise SystemExit("this is not the pre-registered sample")


if __name__ == "__main__":
    main()

"""Cluster games into retention archetypes, test their profiles, export tables and figures.

Usage (from the project root, after src.retention_features):
    .venv/Scripts/python.exe -m src.cluster_archetypes [--smoke]
"""

import argparse
import sqlite3
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src import config as cfg
from src.build_warehouse import Audit
from src.retention_features import (CURVE_COLUMNS, FUNNEL_COLUMNS, output_dirs, print_audit,
                                    write_csv)

K_RANGE = range(2, 9)
MAX_CORRELATION = 0.9        # drop the later of two features that say the same thing
MIN_STABILITY = 0.7          # mean bootstrap ARI
MIN_CLUSTER_SHARE = 0.05
SILHOUETTE_TOLERANCE = 0.03  # the elbow k wins if its silhouette is this close to the best
BOOTSTRAPS = 50
MIN_GROUP = 5                # smallest group that enters a statistical test
PROFILE_VARIABLES = ["list_price_est", "total_reviews", "positive_share", "neg_lt2h_share",
                     "pos_lt2h_share"]
TOP_GENRES = 8
EXPORT_COLUMNS = ["appid", "name", "release_date", "list_price_est", "price_flag",
                  "price_tier", "review_tier", "sample_weight", "total_reviews",
                  "positive_share", "quality_flag", "archetype_id", "archetype",
                  "n_achievements", *FUNNEL_COLUMNS, "neg_reviews_y1", "pos_reviews_y1",
                  "neg_lt2h_y1", "pos_lt2h_y1", "neg_lt2h_share", "neg_lt2h_low",
                  "neg_lt2h_high", "pos_lt2h_share", *CURVE_COLUMNS]

BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#c4c4c4", "#191919", "#666666", "#e6e6e6"
PLOT_STYLE = {
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left",
    "figure.facecolor": "white", "savefig.dpi": 130,
}


# ---------------------------------------------------------------- clustering

def logit(share: pd.Series) -> pd.Series:
    share = share.clip(0.0005, 0.9995)
    return np.log(share / (1 - share))


def build_matrix(games: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Transform, trim outliers, drop near-duplicate features, standardise."""
    x = pd.DataFrame({
        "activation_pct": logit(games["activation_pct"] / 100),
        "median_rel": logit(games["median_rel"]),
        "q25_rel": logit(games["q25_rel"]),
        "rarest_pct": logit(games["rarest_pct"] / 100),
        "decay_slope": games["decay_slope"]})
    x = x.clip(x.quantile(0.01), x.quantile(0.99), axis=1)
    corr = x.corr("spearman").abs()
    kept = []
    for col in x:
        if all(corr.at[col, other] <= MAX_CORRELATION for other in kept):
            kept.append(col)
    dropped = [c for c in x if c not in kept]
    scaled = StandardScaler().fit_transform(x[kept])
    return pd.DataFrame(scaled, columns=kept, index=games.index), dropped


def kmeans(k: int) -> KMeans:
    return KMeans(k, n_init=20, random_state=cfg.RANDOM_SEED)


def bootstrap_stability(x: np.ndarray, k: int, labels: np.ndarray, rounds: int) -> float:
    """Mean agreement between the full solution and ones fitted on resampled games."""
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    scores = []
    for _ in range(rounds):
        sample = x[rng.integers(0, len(x), len(x))]
        model = KMeans(k, n_init=5, random_state=cfg.RANDOM_SEED).fit(sample)
        scores.append(adjusted_rand_score(labels, model.predict(x)))
    return float(np.mean(scores))


def evaluate_k(x: np.ndarray, rounds: int) -> pd.DataFrame:
    rows = []
    for k in K_RANGE:
        if k >= len(x) // 2:
            break
        model = kmeans(k).fit(x)
        ward = AgglomerativeClustering(k).fit_predict(x)
        rows.append({
            "k": k, "inertia": model.inertia_,
            "silhouette": silhouette_score(x, model.labels_),
            "bootstrap_ari": bootstrap_stability(x, k, model.labels_, rounds),
            "ward_ari": adjusted_rand_score(model.labels_, ward),
            "smallest_cluster_share": np.bincount(model.labels_).min() / len(x)})
    table = pd.DataFrame(rows)
    # Elbow: the point furthest below the straight line joining the ends of the curve.
    k01 = (table["k"] - table["k"].min()) / np.ptp(table["k"])
    i01 = (table["inertia"] - table["inertia"].min()) / np.ptp(table["inertia"])
    table["is_elbow"] = (1 - k01 - i01).pipe(lambda d: d == d.max()).astype(int)
    return table


def choose_k(table: pd.DataFrame, strict: bool) -> int:
    """Rule fixed before seeing the full data; see NOTES.md."""
    valid = table[(table["bootstrap_ari"] >= MIN_STABILITY)
                  & (table["smallest_cluster_share"] >= MIN_CLUSTER_SHARE)]
    if valid.empty:
        if strict:
            raise SystemExit("no k passes the stability and size checks:\n" + table.to_string())
        valid = table
    best = valid.loc[valid["silhouette"].idxmax()]
    elbow = valid[valid["is_elbow"] == 1]
    if len(elbow) and elbow["silhouette"].iloc[0] >= best["silhouette"] - SILHOUETTE_TOLERANCE:
        return int(elbow["k"].iloc[0])
    return int(best["k"])


def name_archetypes(games: pd.DataFrame) -> dict[int, str]:
    """Descriptive names from cluster medians compared with cohort terciles."""
    def level(column, value, words):
        low, high = games[column].quantile([1 / 3, 2 / 3])
        return words[0] if value < low else words[2] if value > high else words[1]

    medians = games.groupby("archetype_id")[["activation_pct", "median_rel", "rarest_pct"]].median()
    names = {}
    for cluster, row in medians.iterrows():
        start = level("activation_pct", row["activation_pct"], ("Low", "Typical", "High"))
        depth = level("median_rel", row["median_rel"], ("shallow", "typical", "deep"))
        names[cluster] = f"{start} activation, {depth} progression"
    if len(set(names.values())) < len(names):
        for cluster, row in medians.iterrows():
            tail = level("rarest_pct", row["rarest_pct"], ("hard", "average", "easy"))
            names[cluster] += f", {tail} 100%"
    if len(set(names.values())) < len(names):
        names = {c: f"{n} ({c})" for c, n in names.items()}
    return names


# ---------------------------------------------------------------- statistics

def holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def test_profiles(games: pd.DataFrame, genres: pd.DataFrame) -> pd.DataFrame:
    """Compare archetypes on variables that were not used to build them."""
    columns = ["test", "variable", "comparison", "n", "statistic", "effect_name", "effect_size",
               "p_value"]
    families = []
    omnibus, pairwise = [], []
    for variable in PROFILE_VARIABLES:
        data = games.dropna(subset=[variable])
        groups = {c: g[variable].to_numpy() for c, g in data.groupby("archetype_id")
                  if len(g) >= MIN_GROUP}
        if len(groups) < 2:
            continue
        n = sum(map(len, groups.values()))
        h, p = stats.kruskal(*groups.values())
        omnibus.append(("kruskal_wallis", variable, "all archetypes", n, h,
                        "epsilon_squared", h / (n - 1), p))
        pairs = []
        for a, b in combinations(groups, 2):
            u, p = stats.mannwhitneyu(groups[a], groups[b])
            size = len(groups[a]) * len(groups[b])
            pairs.append(("mann_whitney", variable, f"{a} vs {b}",
                          len(groups[a]) + len(groups[b]), u,
                          "rank_biserial", 2 * u / size - 1, p))
        pairwise.append(pairs)
    families += [omnibus, *pairwise]

    genre_rows = []
    linked = genres[genres["appid"].isin(games["appid"])]
    for genre in linked["genre"].value_counts().index[:TOP_GENRES]:
        has = games["appid"].isin(linked.loc[linked["genre"] == genre, "appid"])
        table = pd.crosstab(games["archetype_id"], has)
        if table.shape[1] < 2:
            continue
        chi2, p, _, expected = stats.chi2_contingency(table, correction=False)
        if expected.min() < 5:  # the chi-square approximation is not reliable
            continue
        genre_rows.append(("chi_square", f"genre: {genre}", "all archetypes", len(games), chi2,
                           "cramers_v", np.sqrt(chi2 / len(games)), p))
    families.append(genre_rows)

    links = []
    for column in FUNNEL_COLUMNS + ["pos_lt2h_share"]:
        data = games.dropna(subset=[column, "neg_lt2h_share"])
        if len(data) >= 10:
            rho, p = stats.spearmanr(data[column], data["neg_lt2h_share"])
            links.append(("spearman", f"neg_lt2h_share ~ {column}", "game level", len(data), rho,
                          "rho", rho, p))
    families.append(links)

    tables = []
    for rows in families:  # Holm correction within each family of tests
        if rows:
            table = pd.DataFrame(rows, columns=columns)
            table["p_holm"] = holm(table["p_value"])
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def profile(games: pd.DataFrame, genres: pd.DataFrame) -> pd.DataFrame:
    grouped = games.groupby(["archetype_id", "archetype"])
    out = grouped.agg(games=("appid", "size"), weight=("sample_weight", "sum"),
                      games_with_proxy=("neg_lt2h_share", "count"),
                      n_achievements=("n_achievements", "median"))
    out["cohort_share"] = out["games"] / len(games)
    # Weighted share estimates the mix in the sampled population, not in all of Steam.
    out["weighted_share"] = out.pop("weight") / games["sample_weight"].sum()
    medians = grouped[FUNNEL_COLUMNS + PROFILE_VARIABLES].median()
    out = out.join(medians.add_prefix("median_"))
    top = {}
    for cluster, group in games.groupby("archetype_id"):
        counts = genres[genres["appid"].isin(group["appid"])]["genre"].value_counts().head(3)
        top[cluster] = "; ".join(f"{g} {n / len(group):.0%}" for g, n in counts.items())
    out = out.reset_index()
    out["top_genres"] = out["archetype_id"].map(top)
    return out


def funnel_curves(games: pd.DataFrame) -> pd.DataFrame:
    groups = [(0, "All games", games)] + [
        (c, g["archetype"].iloc[0], g) for c, g in games.groupby("archetype_id")]
    rows = []
    for cluster, name, group in groups:
        q = group[CURVE_COLUMNS].quantile([0.25, 0.5, 0.75])
        for col in CURVE_COLUMNS:
            rows.append((cluster, name, int(col[-3:]), *q[col]))
    return pd.DataFrame(rows, columns=["archetype_id", "archetype", "achievement_rank_pct",
                                       "unlock_pct_q25", "unlock_pct_median", "unlock_pct_q75"])


# ---------------------------------------------------------------- figures

def save_figure(fig, folder, name: str) -> None:
    fig.savefig(folder / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.png")


def panels(count: int, width=3.6, height=3.1, **kwargs):
    cols = min(count, 3)
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols + 0.6, height * rows + 0.6),
                             squeeze=False, layout="constrained", **kwargs)
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    return fig, list(axes.flat[:count])


def label_edges(axes, xlabel: str, ylabel: str, cols: int = 3) -> None:
    """Label the left column and the lowest visible panel of every column."""
    for i, ax in enumerate(axes):
        lowest, leftmost = i + cols >= len(axes), i % cols == 0
        ax.tick_params(labelbottom=lowest, labelleft=leftmost)
        ax.set_xlabel(xlabel if lowest else "")
        ax.set_ylabel(ylabel if leftmost else "")


def wrap(name: str) -> str:
    return name.replace(", ", ",\n", 1)


def draw_figures(games, x, k_table, chosen, curves, folder) -> None:
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = panels(3)
    for ax, (col, title) in zip(axes, [("inertia", "Elbow: within-cluster inertia"),
                                       ("silhouette", "Silhouette (higher is better)"),
                                       ("bootstrap_ari", "Bootstrap stability (mean ARI)")]):
        ax.plot(k_table["k"], k_table[col], color=BLUE, lw=2, marker="o", ms=6)
        point = k_table.loc[k_table["k"] == chosen, col].iloc[0]
        ax.plot(chosen, point, "o", ms=13, mfc="none", mec=INK, mew=1.5)
        ax.set(title=title, xlabel="number of clusters k", xticks=k_table["k"])
    axes[2].axhline(MIN_STABILITY, color=MUTED, lw=1, ls="--")
    fig.suptitle(f"Choosing the number of archetypes (circled: k = {chosen})", x=0.01, ha="left")
    save_figure(fig, folder, "archetype_k_selection")

    clusters = sorted(games["archetype_id"].unique())
    names = games.groupby("archetype_id")["archetype"].first()
    sizes = games["archetype_id"].value_counts()
    everyone = curves[curves["archetype_id"] == 0]
    fig, axes = panels(len(clusters), sharex=True, sharey=True)
    for ax, cluster in zip(axes, clusters):
        c = curves[curves["archetype_id"] == cluster]
        ax.plot(everyone["achievement_rank_pct"], everyone["unlock_pct_median"], color=MUTED,
                lw=1.5, ls="--", label="All games (median)")
        ax.fill_between(c["achievement_rank_pct"], c["unlock_pct_q25"], c["unlock_pct_q75"],
                        color=BLUE, alpha=0.18, lw=0, label="Middle 50% of games")
        ax.plot(c["achievement_rank_pct"], c["unlock_pct_median"], color=BLUE, lw=2,
                label="Archetype median")
        ax.set(title=f"{wrap(names[cluster])}\n(n = {sizes[cluster]})", ylim=(0, 100))
    label_edges(axes, "achievements, most to least common (%)", "players unlocking (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Achievement drop-off by archetype", x=0.01, ha="left")
    save_figure(fig, folder, "archetype_funnel_curves")

    pca = PCA(2, random_state=cfg.RANDOM_SEED)
    points = pca.fit_transform(x)
    var = pca.explained_variance_ratio_
    fig, axes = panels(len(clusters), sharex=True, sharey=True)
    for ax, cluster in zip(axes, clusters):
        inside = (games["archetype_id"] == cluster).to_numpy()
        ax.scatter(*points[~inside].T, s=10, color=GRAY, lw=0, alpha=0.6)
        ax.scatter(*points[inside].T, s=18, color=BLUE, ec="white", lw=0.4)
        ax.set(title=wrap(names[cluster]))
    label_edges(axes, f"component 1 ({var[0]:.0%} of variance)", f"component 2 ({var[1]:.0%})")
    fig.suptitle("Archetypes in funnel-metric space (PCA; gray = other games)", x=0.01, ha="left")
    save_figure(fig, folder, "archetype_map")

    proxy = games.dropna(subset=["neg_lt2h_share"])
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    fig, ax = plt.subplots(figsize=(8, 0.8 * len(clusters) + 1.6), layout="constrained")
    for y, cluster in enumerate(clusters):
        values = 100 * proxy.loc[proxy["archetype_id"] == cluster, "neg_lt2h_share"]
        ax.scatter(values, y + rng.uniform(-0.22, 0.22, len(values)), s=16, color=BLUE,
                   alpha=0.4, lw=0)
        if len(values):
            ax.plot([values.median()] * 2, [y - 0.34, y + 0.34], color=INK, lw=2)
            ax.annotate(f"{values.median():.0f}%", (values.median(), y - 0.36), ha="center",
                        va="bottom", fontsize=9)
    counts = proxy["archetype_id"].value_counts()
    ax.set_yticks(range(len(clusters)),
                  [f"{wrap(names[c])} (n = {counts.get(c, 0)})" for c in clusters])
    ax.set_ylim(len(clusters) - 0.4, -0.7)
    ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="negative first-year reviews written within 2 hours of playtime (%)",
           title="Refund-zone friction proxy by archetype (line = median)\n"
                 "Proxy from public reviews, not a refund rate")
    save_figure(fig, folder, "archetype_lt2h_negative_share")


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    tables_dir, figures_dir, features_path = output_dirs(args.smoke)
    if not features_path.exists():
        raise SystemExit(f"{features_path.name} not found; run src.retention_features first")
    everything = pd.read_parquet(features_path)
    con = sqlite3.connect(f"{cfg.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        genres = pd.read_sql(
            "SELECT ag.appid, g.genre FROM app_genres ag JOIN genres g USING (genre_id)", con)
    finally:
        con.close()

    games = everything[everything["quality_flag"] == "ok"].reset_index(drop=True)
    x, dropped = build_matrix(games)
    print(f"clustering {len(games)} games on {list(x)}; dropped as redundant: {dropped or 'none'}")
    k_table = evaluate_k(x.to_numpy(), 10 if args.smoke else BOOTSTRAPS)
    chosen = choose_k(k_table, strict=not args.smoke)
    k_table["chosen"] = (k_table["k"] == chosen).astype(int)
    print(k_table.round(3).to_string(index=False))

    games["archetype_id"] = kmeans(chosen).fit_predict(x.to_numpy())
    # Number archetypes from highest to lowest activation so ids do not depend on K-Means order.
    order = games.groupby("archetype_id")["activation_pct"].median().sort_values(ascending=False)
    games["archetype_id"] = games["archetype_id"].map({c: i + 1 for i, c in enumerate(order.index)})
    games["archetype"] = games["archetype_id"].map(name_archetypes(games))

    tests = test_profiles(games, genres)
    profiles = profile(games, genres)
    curves = funnel_curves(games)
    export = everything.merge(games[["appid", "archetype_id", "archetype"]], on="appid",
                              how="left", validate="1:1")[EXPORT_COLUMNS].sort_values("appid")
    counts = ["archetype_id", "n_achievements", "neg_reviews_y1", "pos_reviews_y1",
              "neg_lt2h_y1", "pos_lt2h_y1"]
    export = export.astype({c: "Int64" for c in counts})

    audit = Audit()
    audit.check("export", "cohort_rows", len(export) == len(everything), len(export))
    missing = games["archetype"].isna().sum()
    audit.check("export", "usable_games_without_archetype", missing == 0, missing)
    share = profiles["weighted_share"].sum()
    audit.check("export", "weighted_shares_sum", np.isclose(share, 1), share)
    p_bad = (~tests["p_holm"].between(tests["p_value"] - 1e-12, 1)).sum()
    audit.check("export", "invalid_adjusted_p_values", p_bad == 0, p_bad)

    for name, table in {"retention_games": export.round(4), "funnel_curves": curves.round(2),
                        "archetype_profiles": profiles.round(4),
                        "cluster_k_selection": k_table.round(4),
                        # p-values keep significant digits; rounding would print them as 0
                        "archetype_tests": tests.round({"statistic": 3, "effect_size": 4})
                        }.items():
        if name == "archetype_tests":
            table[["p_value", "p_holm"]] = table[["p_value", "p_holm"]].map(
                lambda p: float(f"{p:.3g}"))
        write_csv(table, tables_dir / f"{name}.csv")
    draw_figures(games, x, k_table, chosen, curves, figures_dir)

    size = sum(f.stat().st_size for f in tables_dir.glob("*.csv"))
    audit.check("export", "app_data_bytes", size <= cfg.MAX_APP_DATA_BYTES, size,
                f"limit {cfg.MAX_APP_DATA_BYTES:,}")
    print_audit(audit)
    print(f"[OK] k = {chosen}, {len(games)} games clustered")


if __name__ == "__main__":
    main()

"""Sessions 1-2: supply, prices, launch timing, and the retention archetypes."""

import plotly.graph_objects as go
import streamlit as st

from src import config as cfg
from views.common import AQUA, BLUE, GRAY, ORANGE, bar, line, show, style, table

HIT = f"share of games with {cfg.HIT_REVIEWS}+ reviews"


def supply() -> None:
    years = table("kpi_yearly_market").query("2015 <= release_year <= 2024")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(bar(years["release_year"], years["paid_releases"], fmt=","))
        show(style(fig, "Paid releases per year", y="games"), years[["release_year", "paid_releases"]],
             "supply_releases")
    with right:
        fig = go.Figure(line(years["release_year"], years["hit_share"]))
        style(fig, "Share of releases that become hits", y=HIT).update_yaxes(tickformat=".0%", rangemode="tozero")
        show(fig, years[["release_year", "hit_share", "median_reviews_all"]], "supply_hits")
    st.caption("Older games had longer to collect reviews, so part of the fall may be mechanical.")

    studios = table("kpi_studio_track_record")
    labels = studios["track_record"].str[3:]
    fig = go.Figure()
    for role, color in (("developer", BLUE), ("publisher", ORANGE)):
        rows = studios["role"] == role
        fig.add_trace(bar(labels[rows], studios.loc[rows, "hit_share"], role.capitalize(), color))
    style(fig, "Hit share by the studio's record at launch, 2015-2024", y=HIT).update_yaxes(tickformat=".0%")
    show(fig, studios, "supply_studios")
    st.caption("Prior games are strictly earlier releases, but their hit status is today's value.")


def price_genre() -> None:
    prices = table("kpi_price_tiers")
    fig = go.Figure()
    for era, color in (("2015-2019", GRAY), ("2020-2024", BLUE)):
        rows = prices[prices["era"] == era]
        fig.add_trace(bar(rows["price_tier"].str[3:].str.replace("$", "&#36;"), rows["hit_share"], era, color))
    style(fig, "Hit share by list price", y=HIT).update_yaxes(tickformat=".0%")
    show(fig, prices, "price_tiers")
    st.caption("\\$100+ is mostly placeholder listings (many at exactly \\$199.99), so it is a separate tier. "
               "Prices are today's store values, and a higher price does not cause a hit.")

    genres = table("kpi_genre_year").query("2015 <= release_year <= 2024")
    names = sorted(genres["genre"].unique())
    default = [g for g in ("Action", "Strategy", "Casual") if g in names]
    chosen = st.multiselect("Genres to compare (up to three)", names, default, max_selections=3)
    if not chosen:
        st.info("Pick at least one genre.")
        return
    left, right = st.columns(2)
    for column, field, title, axis in ((left, "hit_share", "Hit share by genre", HIT),
                                       (right, "paid_releases", "Paid releases by genre", "games")):
        fig = go.Figure()
        for genre, color in zip(chosen, (BLUE, ORANGE, AQUA)):
            rows = genres[genres["genre"] == genre]
            fig.add_trace(line(rows["release_year"], rows[field], genre, color,
                               ".1%" if field == "hit_share" else ","))
        style(fig, title, y=axis).update_yaxes(rangemode="tozero")
        if field == "hit_share":
            fig.update_yaxes(tickformat=".0%")
        with column:
            show(fig, genres.loc[genres["genre"].isin(chosen), ["genre", "release_year", field]],
                 f"genre_{field}")


def timing() -> None:
    crowding = table("kpi_launch_crowding")
    wide = crowding.pivot(index="release_year", columns="crowding_quintile", values="hit_share")
    gap = (wide[5] - wide[1]) * 100
    fig = go.Figure(bar(gap.index, gap.to_numpy(), fmt="+.1f"))
    style(fig, "Hit share of the most crowded fifth of launches minus the least crowded", y="percentage points")
    fig.update_xaxes(dtick=1)
    show(fig, crowding, "timing_crowding")
    st.markdown(f"Crowding counts paid releases within {cfg.CROWDING_DAYS} days either side. The most crowded "
                f"launches did worse in only **{int((gap < 0).sum())} of {len(gap)} years**, so there is no "
                "consistent crowding penalty.")

    release = table("kpi_release_timing")
    left, right = st.columns(2)
    for column, grain, names, title in (
            (left, "month", "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), "Hit share by month"),
            (right, "weekday_0_monday", "Mon Tue Wed Thu Fri Sat Sun".split(), "Hit share by weekday")):
        rows = release[release["grain"] == grain]
        fig = go.Figure(bar(names, rows["hit_share"]))
        style(fig, title, y=HIT, height=320).update_yaxes(tickformat=".0%")
        with column:
            show(fig, rows, f"timing_{grain}")
    st.caption("In the headline prediction model, which also sees price and studio record, month and weekday "
               "add nothing.")

    early = table("kpi_early_access")
    fig = go.Figure()
    for flag, name, color in ((0, "Not in Early Access today", GRAY), (1, "Still in Early Access today", BLUE)):
        rows = early[early["is_early_access_now"] == flag]
        fig.add_trace(line(rows["release_year"], rows["hit_share"], name, color))
    style(fig, "Hit share by Early Access status", y=HIT).update_yaxes(tickformat=".0%", rangemode="tozero")
    show(fig, early, "timing_early")
    st.caption("Steam only marks games that are in Early Access now. Games that left it count as 'not', so this "
               "does not measure the effect of launching in Early Access.")


def retention() -> None:
    profiles, curves = table("archetype_profiles"), table("funnel_curves")
    st.markdown("A sample of 800 paid games with 100+ reviews, so it describes games that **found an audience**, "
                "not flops. The two groups are ends of a continuous range, not natural types.")
    short = {0: "All games", 1: "Deep progression", 2: "Shallow progression"}
    colors = {0: GRAY, 1: BLUE, 2: ORANGE}
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        for number, rows in curves.groupby("archetype_id"):
            fig.add_trace(line(rows["achievement_rank_pct"], rows["unlock_pct_median"], short[number],
                               colors[number], ".1f"))
        style(fig, "Median achievement unlock curve", "achievements, most to least common (%)",
              "players who unlocked it (%)").update_yaxes(rangemode="tozero")
        show(fig, curves, "retention_curves")
    with right:
        fig = go.Figure()
        for column, name, color in (("median_neg_lt2h_share", "Negative reviews", ORANGE),
                                    ("median_pos_lt2h_share", "Positive reviews", BLUE)):
            fig.add_trace(bar(profiles["archetype_id"].map(short), profiles[column], name, color))
        style(fig, "Reviews written within 2 hours of play", y="median share").update_yaxes(tickformat=".0%")
        show(fig, profiles, "retention_lt2h")
    st.caption("The <2h negative review share is a **proxy** for refund-zone friction, not Steam's refund rate. "
               "Curves are ordered by rarity, not by when players meet each achievement.")

    games = table("retention_games").dropna(subset=["archetype_id", "median_rel", "activation_pct"])
    fig = go.Figure()
    for number in (1, 2):
        rows = games[games["archetype_id"] == number]
        fig.add_trace(go.Scatter(
            x=rows["activation_pct"], y=rows["median_rel"], mode="markers", name=short[number], text=rows["name"],
            marker={"size": 8, "color": colors[number], "opacity": 0.65, "line": {"color": "white", "width": 1}},
            hovertemplate="%{text}<br>activation %{x:.0f}%, progression %{y:.2f}<extra></extra>"))
    style(fig, f"{len(games)} clustered games: hover for names", "most common achievement unlocked by (%)",
          "median unlock relative to that", 420)
    show(fig, games[["name", "archetype", "activation_pct", "median_rel", "rarest_pct", "total_reviews",
                     "positive_share", "neg_lt2h_share", "pos_lt2h_share"]], "retention_games")


def render() -> None:
    years = table("kpi_yearly_market").set_index("release_year")
    first, last = years.loc[2015], years.loc[2024]
    st.title("Steam market and player retention")
    st.markdown("How crowded is the PC games market, which launches find an audience, and how far do players "
                f"get? A **hit** here is a paid game with {cfg.HIT_REVIEWS}+ reviews: a public traction proxy, "
                "**not sales**. Everything on this page is an association, not a cause.")
    a, b, c = st.columns(3)
    a.metric("Paid releases in 2024", f"{last['paid_releases']:,.0f}",
             f"{last['paid_releases'] / first['paid_releases']:.1f}x 2015",
             delta_color="off", delta_arrow="off")
    b.metric("Hit share in 2024", f"{last['hit_share']:.1%}", f"{first['hit_share']:.1%} in 2015",
             delta_color="off", delta_arrow="off")
    c.metric("Median reviews, 2024 releases", f"{last['median_reviews_all']:.0f}",
             f"{first['median_reviews_all']:.0f} for 2015", delta_color="off", delta_arrow="off")
    for tab, draw in zip(st.tabs(["Supply & studios", "Price & genre", "Launch timing", "Retention archetypes"]),
                         (supply, price_genre, timing, retention)):
        with tab:
            draw()

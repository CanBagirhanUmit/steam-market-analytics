"""Sessions 1-2: supply, prices, tags, launch timing, disclosed AI use, and the retention archetypes."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as cfg
from views.common import (AQUA, BLUE, GRAY, INK, MUTED, ORANGE, bar, dots, error_bars, line, share_gap, show, style,
                          table)

HIT = f"share of games with {cfg.HIT_REVIEWS}+ reviews"
YEAR_TICKS = [2015, 2018, 2021, 2024]  # few enough to stay horizontal on a phone
TAGS_SHOWN = 15
# Ranked by the end of the interval nearest to 1, so a small tag cannot lead by luck alone.
TAG_VIEWS = {"Highest hit share": ("relative_low", False), "Lowest hit share": ("relative_high", True),
             "Fastest growing": ("growth_low", False), "Most games": ("games", False)}


def supply() -> None:
    years = table("kpi_yearly_market").query("2015 <= release_year <= 2024")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(bar(years["release_year"], years["paid_releases"], fmt=","))
        style(fig, "Paid releases per year", y="games").update_xaxes(tickvals=YEAR_TICKS)
        show(fig, years[["release_year", "paid_releases", "median_reviews_all"]], "supply_releases")
    with right:
        equal_time_chart()
    equal_time_reading()

    studios = table("kpi_studio_track_record")
    labels = studios["track_record"].str[3:]
    fig = go.Figure()
    for role, color in (("developer", BLUE), ("publisher", ORANGE)):
        rows = studios["role"] == role
        fig.add_trace(bar(labels[rows], studios.loc[rows, "hit_share"], role.capitalize(), color))
    style(fig, "Hit share by the studio's record at launch, 2015-2024", y=HIT).update_yaxes(tickformat=".0%")
    show(fig, studios, "supply_studios")
    st.caption("Prior games are strictly earlier releases, but their hit status is today's value.")


def equal_time(window_days: int = cfg.OUTCOME_LONG_DAYS) -> pd.DataFrame:
    """2015-2024 only. 2025 stays out of this table until its blind test is scored."""
    data = table("equal_time_2015_2024")
    return data[(data["window_days"] == window_days) & (data["release_year"] < cfg.BLIND_YEAR)]


def equal_time_chart() -> None:
    data = equal_time()
    fig = go.Figure(line(data["release_year"], data["lifetime_hit_share"], "All reviews to date", ORANGE))
    first_year = line(data["release_year"], data["hit_share"], "First 365 days", BLUE,
                      error_y=error_bars(data["hit_share"], data["low"], data["high"]) | {"color": BLUE},
                      customdata=data[["low", "high"]])
    first_year.hovertemplate = ("%{x}: %{y:.1%} (95% interval %{customdata[0]:.1%} to %{customdata[1]:.1%})"
                                "<extra>First 365 days</extra>")
    fig.add_trace(first_year)
    style(fig, "Share of releases that become hits", y=HIT).update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_xaxes(tickvals=YEAR_TICKS)
    show(fig, data.drop(columns="window_days"), "supply_hits")


def equal_time_reading() -> None:
    data, summary = equal_time().set_index("release_year"), table("equal_time_summary").set_index("measure")
    equal, lifetime = data["hit_share"], data["lifetime_hit_share"]
    value, low, high = summary["value"], summary["low"], summary["high"]
    change, gone = "equal_time_change", "part_of_fall_not_in_equal_time"
    st.subheader("How much of the fall is only time?")
    a, b, c = st.columns(3)
    a.metric("2015 to 2024, all reviews to date", f"{value['lifetime_change'] * 100:+.1f} pts",
             f"{lifetime[2015]:.1%} to {lifetime[2024]:.1%}", delta_color="off", delta_arrow="off")
    b.metric("2015 to 2024, first 365 days", f"{value[change] * 100:+.1f} pts",
             f"95% interval {low[change] * 100:+.1f} to {high[change] * 100:+.1f}", delta_color="off",
             delta_arrow="off")
    c.metric("Part of the fall that disappears", f"{value[gone]:.0%}",
             f"95% interval {low[gone]:.0%} to {high[gone]:.0%}", delta_color="off", delta_arrow="off")
    st.markdown(
        f"A 2015 game has had many more years to reach {cfg.HIT_REVIEWS} reviews than a 2024 game. Counting only "
        f"each game's **first 365 days**, the hit share falls from {equal[2015]:.1%} to {equal[2024]:.1%}, and not "
        f"steadily: it was lowest in {equal.idxmin()} ({equal.min():.1%}), recovered to {equal[2020]:.1%} in 2020 and "
        f"has been **flat at about {equal.loc[2021:].mean():.0%} since 2021**. The all-time share kept falling over "
        f"those years, from {lifetime[2021]:.1%} to {lifetime[2024]:.1%}.")
    short = equal_time(cfg.OUTCOME_SHORT_DAYS).set_index("release_year")["hit_share"]
    shift = (data["if_unavailable_hits"] - equal).max() * 100
    early = data.loc[:2023, "sampled"]
    st.markdown(
        "**What to keep in mind**\n"
        f"- **A sample, weighted back to every game.** It holds {data['sampled'].sum():,} of "
        f"{data['games'].sum():,} games: {early.min()} to {early.max()} a year for 2015-2023 and {data.loc[2024, 'sampled']:,} for 2024. "
        "Bars are 95% intervals. 2024 has almost none because every game with 100+ reviews in the catalog was "
        f"counted. Of the {value['low_group_games']:,.0f} sampled games below that, {value['low_group_hits']:.0f} were "
        "hits. If the sample missed rare ones, the 2024 "
        f"share could be up to {data.loc[2024, 'high_if_missed']:.1%}.\n"
        f"- **{data['unavailable'].sum()} sampled games are unavailable**, {data.loc[2024, 'unavailable']} of them from "
        "2024: Steam no longer returns their reviews. They are left out, not counted as flops. Counting all of them as "
        f"hits would raise no year by more than {shift:.2f} points.\n"
        "- **The gap between the lines is not only late reviews.** The 365-day window starts one day before release, "
        "so it leaves out Early Access reviews. For 2024 that explains the whole gap: with them, the share by day 365 "
        f"is {value['total_by_day_365_share_2024']:.1%}, the same as the all-time {lifetime[2024]:.1%}. Earlier years "
        "were not counted that way.\n"
        "- **Equal time is not equal conditions.** The number of players on Steam and their habit of writing reviews "
        "may have changed, and deleted reviews are gone. None of this shows a cause.")
    st.caption(
        f"The first 90 days show no clear fall either: {short[2015]:.1%} in 2015 and {short[2024]:.1%} in 2024. "
        "All-time counts come from the catalog, whose dates are mixed. Method and sample were pre-registered, but this "
        "was planned for after the 2025 blind test, because it would have included 2025. It is shown earlier without "
        "2025, which is added once that test is scored.")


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
    genre_trends()
    tags()


def genre_trends() -> None:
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


def tags() -> None:
    data = table("market_tags")
    st.subheader("Player tags")
    st.markdown("Each tag is compared with the **other tagged games released in the same year**. A value of 1 means "
                "its games became hits as often as those, 2 means twice as often.")
    choice = st.segmented_control("Tags to show", list(TAG_VIEWS), default="Highest hit share", required=True,
                                  key="tag_view")
    column, ascending = TAG_VIEWS[choice]
    rows = data.sort_values(column, ascending=ascending).head(TAGS_SHOWN)[::-1]
    labels = rows["tag"] + " (" + rows["games"].map("{:,}".format) + ")"
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        for suffix, name, color in (("_20", "Only those with 20 tags", ORANGE), ("", "All games", BLUE)):
            value, low, high = (rows[f"relative{end}{suffix}"] for end in ("", "_low", "_high"))
            fig.add_trace(dots(value, low, high, labels, name, color, ".2f", offsetgroup=name))
        style(fig, "Hit share relative to other tagged games", "times the hit share of other games (log scale)",
              height=560)
        fig.update_layout(scattermode="group", legend_traceorder="reversed")
        fig.update_xaxes(type="log", tickvals=[0.125, 0.25, 0.5, 1, 2, 4], ticktext=["⅛", "¼", "½", "1", "2", "4"])
        fig.add_vline(x=1, line={"color": MUTED, "width": 1})
        show(fig, data, "tags_relative")
    with right:
        fig = go.Figure(dots(rows["growth"], rows["growth_low"], rows["growth_high"], rows["tag"], fmt=".2f"))
        style(fig, "Growth in supply, 2021 to 2024", "2024 / 2021 (log scale)", height=560)
        fig.update_xaxes(type="log", tickvals=[0.25, 0.5, 1, 2, 4, 8], ticktext=["¼", "½", "1", "2", "4", "8"])
        fig.add_vline(x=1, line={"color": MUTED, "width": 1})
        show(fig, rows[::-1][["tag", "games_2021", "games_2024", "growth", "growth_low", "growth_high"]], "tags_growth")

    above, above_20 = data["relative_low"] > 1, data["relative_low_20"] > 1
    st.markdown(f"**Popular games collect more tags, so most tags look better than they are.** Of {len(data)} tags, "
                f"{above.sum()} are clearly above 1 among all tagged games. Among games with the usual maximum of 20 "
                f"tags, only {(above & above_20).sum()} of them still are, and "
                f"{(above & (data['relative_high_20'] < 1)).sum()} are clearly below 1.")
    st.caption("2015-2024 releases, tags with 300+ games; the number of games is in brackets. Genre names and generic "
               "tags such as Singleplayer or Great Soundtrack are left out. 2025 is left out because only 32% of its "
               "games have tags. Bars are 95% intervals from resampling developers, without a correction for looking "
               "at many tags. Growth is the change in a tag's share of tagged games. It "
               "starts in 2021 because earlier games carry fewer tags. Players can add tags after "
               "launch, so a tag may be a result of success, not a reason for it. The prediction model never uses tags.")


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
    genre_crowding()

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


def genre_crowding() -> None:
    data = table("kpi_genre_crowding")
    fifths = data.assign(hits=(data["games"] * data["hit_share"]).round()).set_index(["crowding_quintile", "genre"])
    most, least = fifths.loc[5], fifths.loc[1]
    gap, low, high = share_gap(most["hits"], most["games"], least["hits"], least["games"])
    rivals = "mean_same_genre_rivals_28d"
    rows = pd.DataFrame({"genre": gap.index, "gap": gap * 100, "low": low * 100, "high": high * 100,
                         "rivals_most_crowded": most[rivals], "rivals_least_crowded": least[rivals],
                         "games_most_crowded": most["games"],
                         "games_least_crowded": least["games"]}).sort_values("gap")
    labels = [f"{g} ({a:.0f} vs {b:.0f} rivals)" for g, a, b in
              zip(rows["genre"], rows["rivals_most_crowded"], rows["rivals_least_crowded"])]
    fig = go.Figure(dots(rows["gap"], rows["low"], rows["high"], labels, fmt="+.1f"))
    style(fig, "Same-genre crowding: hit share of the most crowded fifth minus the least crowded, 2015-2024",
          "percentage points, with 95% intervals", height=400)
    fig.add_vline(x=0, line={"color": MUTED, "width": 1})
    show(fig, rows[::-1].round(2), "timing_genre_crowding")
    action = rows.set_index("genre").loc["Action"]
    worse, better = rows.loc[rows["high"] < 0, "genre"], rows.loc[rows["low"] > 0, "genre"]
    st.markdown(f"Against rivals of the same genre there is **no consistent penalty either**: the most crowded fifth "
                f"did better in **{int((rows['gap'] > 0).sum())} of {len(rows)} genres**. The interval lies fully "
                f"above zero for {', '.join(sorted(better)) or 'no genre'} and fully below zero for "
                f"{', '.join(sorted(worse)) or 'no genre'}.")
    st.caption(f"The contrast is weak: even the least crowded fifth of Action games faced "
               f"{action['rivals_least_crowded']:.0f} rivals, against {action['rivals_most_crowded']:.0f} in the most "
               "crowded. Nobody launched into an empty market, so this cannot show what that would do. Fifths are "
               "ranked within each release year. A game with several genres counts in each. The intervals treat games "
               "as independent and are not corrected for nine comparisons. Studios also choose their dates, so better "
               "results in busy weeks do not mean that crowding helps.")


def ai_results(year: int) -> tuple | None:
    """Summary and score bands of one year, or None while that year has not been analysed."""
    folder = cfg.BLIND_DIR if year == cfg.BLIND_YEAR else cfg.APP_DATA_DIR
    files = [folder / f"ai_outcomes_{year}.csv", folder / f"ai_outcome_bands_{year}.csv"]
    if not all(f.exists() for f in files):
        return None
    return pd.read_csv(files[0]).set_index("measure"), pd.read_csv(files[1])


def ai_supply() -> None:
    data = table("ai_supply")
    firm, late = data[data["provisional"] == 0], data[data["provisional"] == 1]
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data["quarter"].tail(len(late) + 1), y=data["disclosed_share"].tail(len(late) + 1), mode="lines",
            line={"color": BLUE, "width": 2, "dash": "dot"}, hoverinfo="skip", showlegend=False))
        fig.add_trace(line(firm["quarter"], firm["disclosed_share"], "Disclosed AI use"))
        fig.add_trace(go.Scatter(
            x=late["quarter"], y=late["disclosed_share"], name="Provisional", mode="markers",
            marker={"size": 10, "color": "white", "line": {"color": BLUE, "width": 2}},
            hovertemplate="%{x}: %{y:.1%}<extra>Provisional</extra>"))
        style(fig, "Share of paid releases that disclose AI use", y="share of releases")
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_xaxes(categoryorder="array", categoryarray=list(data["quarter"]))
        rule_change = list(data["quarter"]).index("2026-Q1") - 0.5
        fig.add_vline(x=rule_change, line={"color": MUTED, "width": 1})
        fig.add_annotation(x=rule_change, y=0.04, yref="paper", text="Valve narrows the rules ", showarrow=False,
                           xanchor="right", font={"color": INK, "size": 12})
        show(fig, data, "ai_supply")
    with right:
        fig = go.Figure()
        fig.add_trace(bar(firm["quarter"], firm["paid_releases"], "Paid releases", fmt=","))
        fig.add_trace(bar(late["quarter"], late["paid_releases"], "Provisional", GRAY, fmt=","))
        style(fig, "Paid releases by listed quarter", y="games").update_layout(barmode="overlay")
        show(fig, data[["quarter", "paid_releases", "provisional"]], "ai_releases")
    last, before = late.iloc[-1], data.set_index("quarter")["paid_releases"]["2026-Q2"]
    st.caption(f"**{last['quarter']} is provisional.** The catalog lists {last['paid_releases']:,} releases for it, "
               f"against {before:,} in 2026-Q2, although the data ends on 20 December. That jump suggests that many of "
               "these release dates are wrong, so both the count and the share may change.")


def ai_outcomes() -> None:
    results = {year: ai_results(year) for year in (2024, cfg.BLIND_YEAR)}
    ready = [year for year, found in results.items() if found]
    year = ready[0]
    if len(ready) > 1:
        year = st.segmented_control("Release year", ready, default=ready[0], required=True, key="ai_year")
    summary, bands = results[year]
    value, low, high = summary["value"], summary["low"], summary["high"]
    note = " (exploratory)" if year == 2024 else ""
    st.subheader(f"Do games that disclose AI use become hits? {year} releases{note}")
    left, right = st.columns([3, 2])
    with left:
        names = ["Disclosed AI use", "Not disclosed,<br>scored alike", "Not disclosed,<br>all games"]
        keys = ["hit_share_disclosed", "expected_if_undisclosed", "hit_share_undisclosed"]
        fig = go.Figure(bar(names, value[keys], error_y=error_bars(value[keys], low[keys], high[keys])))
        fig.update_traces(marker_color=[BLUE, GRAY, GRAY], width=0.5)
        style(fig, "Hit share, with 95% intervals", y=HIT, height=420)
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        show(fig, summary.reset_index(), "ai_outcomes")
    gap = "adjusted_gap"
    unclear = low[gap] <= 0 <= high[gap]
    with right:
        a, b = st.columns(2)
        a.metric("Raw gap", f"{value['raw_gap'] * 100:+.1f} pts",
                 f"{low['raw_gap'] * 100:+.1f} to {high['raw_gap'] * 100:+.1f}", delta_color="off", delta_arrow="off")
        b.metric("Gap to games scored alike", f"{value[gap] * 100:+.1f} pts",
                 f"{low[gap] * 100:+.1f} to {high[gap] * 100:+.1f}", delta_color="off", delta_arrow="off")
        st.markdown(f"Games that disclose AI use were hits less often ({value['hit_share_disclosed']:.1%} against "
                    f"{value['hit_share_undisclosed']:.1%})." if value["raw_gap"] < 0 else
                    f"Games that disclose AI use were hits at least as often ({value['hit_share_disclosed']:.1%} "
                    f"against {value['hit_share_undisclosed']:.1%}).")
        st.markdown("Compared with games the frozen model gave a similar chance before launch, "
                    + ("**no clear difference remains**: the interval includes zero." if unclear else
                       "**a gap remains**: the interval does not include zero.")
                    + f" The adjusted odds ratio is {value['adjusted_odds_ratio']:.2f} "
                      f"({low['adjusted_odds_ratio']:.2f} to {high['adjusted_odds_ratio']:.2f}).")
        st.markdown("**What this can and cannot show**\n"
                    "- It measures *disclosed* AI use. Games that do not disclose may use AI too.\n"
                    "- Budget and team size are not observed, so any gap may come from them. It says nothing about "
                    "what AI use does to a game.\n"
                    f"- It rests on {value['hits_disclosed']:.0f} hits among {value['games_disclosed']:,.0f} games "
                    "that disclose.")

    fig = go.Figure()
    labels = [f"{a:.0%}-{b:.0%}" for a, b in zip(bands["score_from"], bands["score_to"])]
    bands = bands.assign(label=labels)
    for flag, name, color in ((0, "Not disclosed", GRAY), (1, "Disclosed AI use", BLUE)):
        rows = bands[bands["disclosed"] == flag]
        fig.add_trace(bar(rows["label"], rows["hit_share"], name, color,
                          error_y=error_bars(rows["hit_share"], rows["low"], rows["high"])))
    style(fig, "Hit share of games with a similar predicted chance", "chance of a hit predicted before launch", HIT)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    show(fig, bands.drop(columns="label"), "ai_bands")
    st.caption("The adjusted gap comes from a logistic regression of the hit on the disclosure and the frozen model's "
               "score; its intervals resample whole developers. The bands show the same comparison without a "
               "regression, and few games that disclose are in the higher ones. "
               + ("2024 labels are today's catalog counts." if year == 2024 else
                  "2025 labels count all reviews by day 365."))
    if results[cfg.BLIND_YEAR] is None:
        start = pd.Timestamp(cfg.BLIND_DOWNLOAD_FROM)
        st.info(f"**2025 is not analysed yet.** The same code runs on 2025 once, after the blind test is scored. Its "
                f"outcomes are not downloaded before {start.day} {start:%B %Y}. "
                "No outcome is analysed for 2026.")


def ai_disclosure() -> None:
    st.markdown("Steam has asked developers to disclose generative AI use since January 2024. These figures count "
                "what developers **disclosed**, not actual AI use. In January 2026 Valve narrowed what must be "
                "disclosed, so **2026 is not directly comparable** with earlier years.")
    ai_supply()
    ai_outcomes()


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
    b.metric("Hit share in 2024, all reviews to date", f"{last['hit_share']:.1%}", f"{first['hit_share']:.1%} in 2015",
             delta_color="off", delta_arrow="off")
    c.metric("Median reviews, 2024 releases", f"{last['median_reviews_all']:.0f}",
             f"{first['median_reviews_all']:.0f} for 2015", delta_color="off", delta_arrow="off")
    for tab, draw in zip(st.tabs(["Supply & studios", "Price & genre", "Launch timing", "AI disclosure",
                                  "Retention archetypes"]),
                         (supply, price_genre, timing, ai_disclosure, retention)):
        with tab:
            draw()

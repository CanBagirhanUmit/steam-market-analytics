"""Session 3: how far public signals track official sales, and the Cyberpunk 2077 case."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import config as cfg
from views.common import AQUA, BLUE, GRAY, MUTED, ORANGE, bar, error_bars, line, show, style, table

MODELS = {"fixed_multiplier": "Fixed 30 units per review", "refit_median_multiplier": "Refitted multiplier",
          "ridge": "Ridge regression"}


def calibration() -> None:
    metrics = table("calibration_metrics").query("scenario == 'primary' and validation == 'leave_one_out'")
    metrics = metrics.set_index("model").loc[list(MODELS)]
    games = table("calibration_games")
    fitted = games.dropna(subset=["predicted_ridge"])
    st.warning("These are official units on **all platforms**, consoles included. They are not Steam sales, and "
               f"the fit covers only {len(fitted)} games above 1M units from two publishers. It should not be "
               "applied to the whole catalog.", icon=":material/warning:")
    left, right = st.columns([2, 3])
    with left:
        fig = go.Figure(bar(["Fixed 30x", "Refitted", "Ridge"], metrics["mape"], error_y=error_bars(
            metrics["mape"], metrics["mape_low"], metrics["mape_high"])))
        style(fig, "Average error on held-out games", y="MAPE, 95% interval", height=430)
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        show(fig, metrics.reset_index()[["model", "n", "mape", "mape_low", "mape_high", "r2_log"]], "sales_mape")
    with right:
        name = st.segmented_control("Estimate", list(MODELS), default="ridge", format_func=MODELS.get,
                                    key="sales_model") or "ridge"
        actual, predicted = fitted["official_units_millions"], fitted[f"predicted_{name}"]
        ends = [min(actual.min(), predicted.min()) * 0.8, max(actual.max(), predicted.max()) * 1.25]
        fig = go.Figure(go.Scatter(x=ends, y=ends, mode="lines", line={"color": GRAY, "dash": "dash"},
                                   hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=actual, y=predicted, mode="markers", text=fitted["game_title"], showlegend=False,
            marker={"size": 10, "color": BLUE, "line": {"color": "white", "width": 1}},
            hovertemplate="%{text}<br>official %{x:.1f}M, predicted %{y:.1f}M<extra></extra>"))
        style(fig, f"{MODELS[name]}: predicted against official units", "official units (millions)",
              "predicted (millions)", 350)
        fig.update_xaxes(type="log", dtick=1)
        fig.update_yaxes(type="log", dtick=1)
        show(fig, fitted[["game_title", "publisher", "as_of_date", "official_units_millions",
                          f"predicted_{name}", "source_url"]], "sales_scatter")
    st.markdown("Units grow more slowly than reviews, so a single multiplier undershoots small games and "
                "overshoots big ones. Much of the fixed multiplier's error is expected, because its target "
                "includes consoles.")
    st.subheader("PC-only checks")
    st.dataframe(table("pc_reference_multipliers"), hide_index=True, key="pc_reference")
    st.caption("The only PC-specific disclosures in the calibration set. They include copies sold outside Steam.")
    indie_stress_test()


def indie_stress_test() -> None:
    rows = table("indie_ood")
    total = rows[rows["units_scope"] == "total"].set_index("game_label")
    ratio = total["predicted_ridge"] / total["official_units_millions"]
    pc = rows[(rows["units_scope"] == "pc_subset") | rows["platforms_covered"].str.startswith("PC only")]
    st.subheader("Stress test: the frozen formula on three indie games")
    st.warning(f"**Do not use this calibration for indie games.** It predicts {ratio['Inscryption']:.1f}x the official "
               f"units of Inscryption and {ratio['Hollow Knight (2017)']:.1f}x those of Hollow Knight (2017). "
               f"Stardew Valley comes out close ({ratio['Stardew Valley']:.2f}x), but its total includes mobile copies, "
               "so errors may be cancelling out.", icon=":material/warning:")
    percent = "{:+.0%}".format
    st.markdown("**All platforms the game was sold on at that date**")
    st.dataframe(pd.DataFrame({
        "Game": total.index, "As of": total["as_of_date"],
        "Official": total["official_units_millions"].map("{:g}M".format),
        "Ridge": total["predicted_ridge"].map("{:.1f}M".format), "Ridge error": total["error_ridge"].map(percent),
        "Refitted error": total["error_refit_median_multiplier"].map(percent),
        "30x error": total["error_fixed_multiplier"].map(percent),
        "Platforms": total["platforms_covered"]}), hide_index=True, key="indie_total")
    st.markdown("**PC copies only, against the assumed 30 per review**")
    st.dataframe(pd.DataFrame({
        "Game": pc["game_label"], "As of": pc["as_of_date"],
        "PC units": pc["official_units_millions"].map("{:g}M".format),
        "PC units per Steam-purchase review": pc["units_per_review_steam"].map("{:.0f}".format)}),
        hide_index=True, key="indie_pc")
    st.caption("Nothing was refitted. Hollow Knight (2017) is the original game, not Silksong; its August 2025 figure "
               "is a late milestone. Official figures are rounded or minimums, so errors are approximate. Three "
               "hand-picked successes show a mismatch; they cannot estimate an error rate for indie games.")
    with st.expander("Show the numbers and sources"):
        st.dataframe(rows, hide_index=True, key="indie_numbers")


def cyberpunk() -> None:
    quarters = table("cyberpunk_quarterly")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, subplot_titles=(
        "CD PROJEKT RED segment revenue (PLN millions)", "Steam reviews of Cyberpunk 2077"))
    fig.add_trace(bar(quarters["period"], quarters["red_segment_revenue_pln_m"], "Revenue", GRAY, fmt=",.0f"), 1, 1)
    fig.add_trace(bar(quarters["period"], quarters["reviews"], "Reviews", BLUE, fmt=",.0f"), 2, 1)
    style(fig, "Official revenue and Steam review volume by quarter", height=480).update_layout(showlegend=False)
    show(fig, quarters, "cyberpunk_quarters")
    rows = table("cyberpunk_correlations").set_index(["measure", "sample"])
    level = rows.loc[("level", "full_quarters")]
    change = rows.loc[("quarter_on_quarter_change", "full_quarters")]
    st.markdown(f"Leaving out the partial launch quarter, rank correlation is **{level['spearman_rho']:.2f}** on "
                f"levels (p = {level['p_circular_shift']:.3f}) and **{change['spearman_rho']:.2f}** on changes "
                f"(p = {change['p_circular_shift']:.3f}). With {level['quarters']:.0f} quarters this is weak "
                "evidence, and the revenue also includes The Witcher.")

    monthly = table("cyberpunk_review_timeline").query("granularity == 'monthly'")
    fig = go.Figure(line(monthly["window_start"], monthly["positive_share"], "Positive share"))
    fig.update_traces(marker={"size": 5})
    fig.add_vline(x=cfg.SALES_HALT_DATE, line={"color": ORANGE, "width": 1.5})
    fig.add_annotation(x=cfg.SALES_HALT_DATE, y=0.02, yref="paper", text="Russia/Belarus sales halt",
                       showarrow=False, xanchor="left", xshift=4, font={"color": MUTED, "size": 11})
    for name, (start, _) in cfg.CYBERPUNK_EVENTS.items():
        fig.add_vline(x=start, line={"color": GRAY, "width": 1.5, "dash": "dot"})
        label = name.split(" + ")[-1]  # the full names would overlap
        fig.add_annotation(x=start, y=1, yref="paper", text=label, showarrow=False, yanchor="bottom",
                           xanchor="right" if name == "Patch 1.5" else "left", font={"color": MUTED, "size": 11})
    style(fig, "Positive review share by month", y="positive share").update_yaxes(tickformat=".0%")
    show(fig, monthly, "cyberpunk_sentiment")
    st.markdown("Updates brought **volume**, not an immediate jump in sentiment; approval recovered gradually. "
                "The March 2022 dip starts the day sales were halted in Russia and Belarus, and most of its "
                "negative reviews are in Simplified Chinese. The data shows timing and language, not motive.")

    windows = table("cyberpunk_event_windows")
    fig = go.Figure()
    phases = {"days_1_4_mechanical": "days 1-4", "days_5_28": "days 5-28", "steady_state": "steady state"}
    labels = windows["event"] + ", " + windows["phase"].replace(phases).str.replace("_", " ")
    for column, name, color in (("neg_lt2h_share", "Negative reviews", ORANGE),
                                ("pos_lt2h_share", "Positive reviews", BLUE)):
        fig.add_trace(bar(windows[column], labels, name, color, horizontal=True))
    style(fig, "Reviews written within 2 hours of play, by window", x="share of reviews", height=560)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    show(fig, windows, "cyberpunk_lt2h")
    st.caption("A **proxy** for refund-zone friction, not a refund rate. The first four days are high mechanically: "
               "few players could have passed 2 hours. After that, the proxy does not show the recovery.")


def revenue() -> None:
    proxy = table("kpi_revenue_proxy")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(bar(proxy["release_year"], proxy["gross_revenue_proxy_musd"] / 1000, fmt=".1f"))
        show(style(fig, "Gross revenue proxy by release year", y="USD billions (proxy)"), proxy, "revenue_total")
    with right:
        fig = go.Figure(line(proxy["release_year"], proxy["median_game_proxy_usd"], color=AQUA, fmt=",.0f"))
        style(fig, "Revenue proxy of the median game", y="USD (proxy)").update_yaxes(rangemode="tozero")
        show(fig, proxy[["release_year", "median_game_proxy_usd"]], "revenue_median")
    share = proxy.set_index("release_year")["top_1pct_share_of_proxy"]
    st.markdown(f"**The top 1% of games hold {share[2024]:.0%} of the 2024 proxy** ({share[2015]:.0%} for 2015).")
    st.caption(f"Proxy = reviews x {cfg.SALES_PER_REVIEW_ASSUMPTION} assumed owners per review x today's list "
               "price. The 30 is uncalibrated, and list price ignores discounts. This is not Steam revenue; use it "
               "for shape and concentration, not dollar levels.")


def render() -> None:
    st.title("Sales proxy and the Cyberpunk 2077 case")
    st.markdown("Valve does not publish sales. How far can public review counts stand in for them? Official figures "
                "come from Capcom's Platinum Titles page and CD PROJEKT investor reports.")
    for tab, draw in zip(st.tabs(["Calibration against official sales", "Cyberpunk 2077", "Revenue proxy"]),
                         (calibration, cyberpunk, revenue)):
        with tab:
            draw()

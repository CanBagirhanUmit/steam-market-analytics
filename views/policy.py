"""Session 5: calibrated probabilities, the signing threshold tau*, and local explanations."""

import plotly.graph_objects as go
import streamlit as st

from views.common import (AQUA, BLUE, GRAY, MODEL_NAMES, ORANGE, bar, error_bars, line, lock, money, show,
                          style, table, waterfall)

YEARS = {"2024 (Test)": "decision_test_", "2023 (Validation)": "decision_"}
CASE_TYPES = {"hit_signed": "Hit, signed", "hit_missed": "Hit, missed", "false_alarm": "False alarm",
              "near_threshold": "Close to the threshold"}


def calibration(prefix: str) -> None:
    bands = table(f"{prefix}reliability")
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", hoverinfo="skip",
                               line={"color": GRAY, "dash": "dash"}))
    for method, name, color in (("raw", "Raw", ORANGE), ("intercept_shift", "Calibrated", BLUE)):
        rows = bands[bands["method"] == method]
        fig.add_trace(go.Scatter(
            x=rows["mean_predicted"], y=rows["hit_rate"], mode="lines+markers", name=name, customdata=rows["n"],
            line={"color": color, "width": 2}, marker={"size": 8},
            error_y=error_bars(rows["hit_rate"], rows["hit_rate_low"], rows["hit_rate_high"]),
            hovertemplate="predicted %{x:.1%}, actual %{y:.1%}<br>%{customdata:,} games<extra>" + name + "</extra>"))
    style(fig, "Predicted chance against what happened", "mean predicted probability", "actual hit rate", 430)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    scores = table(f"{prefix}calibration").set_index("method").loc[["raw", "intercept_shift"]].reset_index()
    left, right = st.columns([3, 2])
    with left:
        show(fig, bands, "reliability")
    with right:
        st.dataframe(scores[["method", "log_loss", "brier", "mean_predicted", "hit_rate"]], hide_index=True,
                     key="calibration_scores")
        st.markdown("Hit rates kept falling after the training years, so raw scores run too high. One number fitted "
                    f"on 2023 (**{lock()['calibrator']['intercept']:.2f}** log-odds) corrects the level. It keeps "
                    "the ranking, so it does not find better games; it makes the probability usable.")
        st.markdown("**Weak spot:** the highest scores are still too confident, more so in 2024.")


def policy(prefix: str) -> None:
    payoff, tau = lock()["payoff"], lock()["tau_star"]
    st.markdown(f"**The question:** sign a game for a {money(payoff['stake_usd'])} stake, or pass for nothing? "
                f"A signed hit earns {money(payoff['gain_hit_usd'])} and a signed flop loses the whole stake. "
                "Signing pays when *p x gain > (1 - p) x loss*, which gives "
                f"**tau\\* = {tau:.3f}**.".replace("$", "\\$"))
    policies = table(f"{prefix}policies")
    rows = policies[~policies["policy"].isin(("sign all", "sign none"))].iloc[::-1]
    fig = go.Figure(bar(rows["net_payoff_usd"] / 1e6, rows["policy"], horizontal=True, fmt=",.1f", error_x=error_bars(
        rows["net_payoff_usd"] / 1e6, rows["net_payoff_low"] / 1e6, rows["net_payoff_high"] / 1e6)))
    style(fig, "Net payoff proxy by signing rule", x="USD millions, 95% interval", height=340)
    show(fig, policies, "policies")
    everything = policies.set_index("policy").loc["sign all", "net_payoff_usd"]
    st.markdown(f"Signing every game would lose {money(-everything)}. The threshold clearly beats a calibrated 0.50 "
                "and the top-10% rule, but **not a raw 0.50**: that cut-off happens to equal a calibrated 0.31, close "
                "to tau\\*. The agreement disappears at other payoff ratios.".replace("$", "\\$"))

    curve = table(f"{prefix}sensitivity")
    fig = go.Figure()
    for column, name, color in (("net_payoff_stakes", "Threshold set for the ratio", BLUE),
                                ("raw_050_stakes", "Raw 0.50", ORANGE), ("top_decile_stakes", "Top 10%", AQUA)):
        fig.add_trace(line(curve["gain_loss_ratio"], curve[column], name, color, ",.0f"))
    style(fig, "Net payoff as the gain-to-loss ratio changes", "gain on a hit / loss on a flop", "payoff, in stakes")
    show(fig, curve, "sensitivity")
    st.caption("All dollar figures are **proxies**: they rest on 30 assumed owners per review and assumed deal terms. "
               "Payoffs in stakes depend only on the ratio. Change the terms on the Launch Simulator page.")


def explanations() -> None:
    st.caption("All explanations use 2023 games, whichever year is selected above.")
    groups = table("decision_shap_groups")
    fig = go.Figure()
    order = groups.query("model == 'logistic_regression'").sort_values("mean_abs_shap")["group"]
    for model, color in (("lightgbm", GRAY), ("logistic_regression", BLUE)):
        rows = groups[groups["model"] == model].set_index("group").loc[order]
        fig.add_trace(bar(rows["mean_abs_shap"], rows.index, MODEL_NAMES[model], color, horizontal=True, fmt=".2f"))
    style(fig, "Average size of each group's effect", x="mean |SHAP| (log-odds)", height=400)
    show(fig, groups, "shap_groups")

    st.subheader("Case studies")
    cases = table("decision_cases")
    kind = st.segmented_control("Outcome", list(CASE_TYPES), default="hit_signed", format_func=CASE_TYPES.get,
                                key="case_type") or "hit_signed"
    rows = cases[cases["case_type"] == kind].set_index("appid")
    appid = st.selectbox("Game", rows.index, format_func=rows["name"].get, key=f"case_{kind}")
    case = rows.loc[appid]
    a, b, c = st.columns(3)
    a.metric("Calibrated chance of a hit", f"{case['p_calibrated']:.1%}")
    b.metric("Decision", "Sign" if case["signed"] else "Pass")
    c.metric("Reviews at the snapshot", f"{case['reviews_all_games']:,.0f}")
    parts = table("decision_case_shap").query("case_type == @kind and appid == @appid")
    fig = waterfall(parts["feature"].tolist(), parts["value"].tolist(), parts["shap_log_odds"], case["base_log_odds"],
                    f"Why the model scored {case['name']} this way")
    show(fig, parts[["group", "feature", "value", "shap_log_odds"]], "case_waterfall")
    st.markdown("The model rewards track record and price. It therefore misses breakout debuts and overrates weaker "
                "releases from established publishers. Contributions are associations, not causes.")


def render() -> None:
    st.title("Calibration and publisher policy")
    st.markdown("From a score to a decision: correct the probabilities, then sign only the games whose expected "
                "payoff is positive. The threshold was locked on 2023 and applied once to 2024.")
    year = st.segmented_control("Year", list(YEARS), default="2024 (Test)", key="policy_year") or "2024 (Test)"
    prefix = YEARS[year]
    best = table(f"{prefix}policies").set_index("policy").loc["calibrated, tau*"]
    a, b, c = st.columns(3)
    a.metric("Games signed at tau*", f"{best['signed']:,.0f}", f"of {best['games']:,.0f}",
             delta_color="off", delta_arrow="off")
    b.metric("Hit rate of signed games", f"{best['precision']:.0%}",
             f"{(best['hits_signed'] + best['hits_missed']) / best['games']:.1%} overall",
             delta_color="off", delta_arrow="off")
    c.metric("Net payoff proxy", money(best["net_payoff_usd"]),
             f"95% interval {money(best['net_payoff_low'])} to {money(best['net_payoff_high'])}",
             delta_color="off", delta_arrow="off")
    first, second, third = st.tabs(["Signing policy", "Calibration", "Explanations"])
    with first:
        policy(prefix)
    with second:
        calibration(prefix)
    with third:
        explanations()

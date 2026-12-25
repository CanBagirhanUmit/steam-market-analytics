"""Session 4: the pre-launch hit model, and the evidence that it does not leak."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as cfg
from views.common import BLUE, GRAY, MODEL_NAMES, bar, error_bars, show, style, table

BANNED = pd.DataFrame([
    ("Reviews, scores, players, playtime, Metacritic", "Measured after launch."),
    ("Achievement and retention metrics", "Measured after launch."),
    ("User tags", "Added by players, and games with no reviews have none, so tags give away the outcome."),
    ("Language counts", "Today's store value: a game that sells well may add translations."),
    ("DLC, achievement and trading card counts", "Can be added or unlocked after launch."),
    ("Early Access flag", "Only marks games that are in Early Access today."),
    ("Crowding in the next 14 days", "Needs competitors' future release dates."),
    ("Current discount", "Recorded at the snapshot, after launch."),
], columns=["Banned input", "Why"])


def performance() -> None:
    test = table("prelaunch_test_metrics").assign(period="2024 (Test)")
    validation = table("prelaunch_validation_metrics").query("split == 'val_b'").assign(period="2023 (Validation)")
    both = pd.concat([test, validation])
    both["Model"] = both["model"].map(MODEL_NAMES)
    st.dataframe(
        both[["period", "Model", "pr_auc", "pr_auc_low", "pr_auc_high", "roc_auc", "brier", "log_loss",
              "top_decile_lift"]],
        hide_index=True, key="model_metrics", column_config={
            "period": "Period", "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "pr_auc_low": st.column_config.NumberColumn("95% low", format="%.4f"),
            "pr_auc_high": st.column_config.NumberColumn("95% high", format="%.4f"),
            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "brier": st.column_config.NumberColumn("Brier", format="%.4f"),
            "log_loss": st.column_config.NumberColumn("Log loss", format="%.4f"),
            "top_decile_lift": st.column_config.NumberColumn("Top-10% lift", format="%.1fx")})
    st.markdown("**Logistic regression is the headline model.** LightGBM had to beat it clearly on 2023. It did "
                "at first, but not after language counts were dropped as a leakage risk, a decision made after seeing "
                "2023 results. LightGBM then scored higher on 2024, but switching now would mean choosing a model on "
                "the test set.")

    deciles = pd.concat([table("prelaunch_deciles").query("split == 'val_b'"), table("prelaunch_test_deciles")])
    deciles = deciles[deciles["model"] == "logistic_regression"]
    fig = go.Figure()
    for split, name, color in (("val_b", "2023", GRAY), ("test", "2024", BLUE)):
        rows = deciles[deciles["split"] == split]
        fig.add_trace(bar(rows["decile"], rows["hit_rate"], name, color, error_y=error_bars(
            rows["hit_rate"], rows["hit_rate_low"], rows["hit_rate_high"])))
    style(fig, "Actual hit rate by score decile (1 = highest scores)", "score decile", "hit rate, 95% interval")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(dtick=1)
    show(fig, deciles, "deciles")

    segments = table("prelaunch_error_segments").query("model == 'logistic_regression'")
    with st.expander("Where the model is weak (2023)"):
        st.dataframe(segments.drop(columns="model"), hide_index=True, key="segments")


def drivers() -> None:
    left, right = st.columns(2)
    importance = table("prelaunch_importance").query("model == 'logistic_regression'").sort_values("pr_auc_drop")
    with left:
        fig = go.Figure(bar(importance["pr_auc_drop"], importance["group"], horizontal=True, fmt=".3f"))
        style(fig, "PR-AUC lost when a group is shuffled (2023)", x="drop in PR-AUC", height=400)
        show(fig, importance, "importance")
    ablations = table("prelaunch_ablations").query(
        "model == 'logistic_regression' and split == 'val_b' and kind == 'ablation'").sort_values("pr_auc_change")
    with right:
        change = ablations["pr_auc_change"]
        fig = go.Figure(go.Scatter(
            x=change, y=ablations["scenario"], mode="markers", marker={"size": 10, "color": BLUE},
            error_x=error_bars(change, ablations["pr_auc_change_low"], ablations["pr_auc_change_high"]),
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
        fig.add_vline(x=0, line={"color": GRAY, "width": 1})
        style(fig, "Change in PR-AUC when inputs are changed (2023)", x="change, 95% interval", height=400)
        show(fig, ablations[["scenario", "pr_auc", "pr_auc_change", "pr_auc_change_low", "pr_auc_change_high",
                             "note"]], "ablations")
    st.markdown("Publisher record and price carry most of the signal. Language counts and unlagged studio history "
                "would **raise** the score, but both may contain information from after launch, so they stay out.")


def audit() -> None:
    splits = pd.DataFrame([(name, f"{a}-{b}" if a != b else str(a), use) for (name, (a, b)), use in zip(
        cfg.PRELAUNCH_SPLITS.items(), ("Fit the models", "Tune hyperparameters",
                                       "Choose the model, calibrate, set the threshold", "Final test, run once"))],
        columns=["Split", "Release years", "Use"])
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Split by release date")
        st.table(splits.set_index("Split"))
        st.markdown(f"The {len(cfg.PRELAUNCH_FEATURES)} inputs are an allowlist. Studio history counts only games "
                    f"released at least **{cfg.HISTORY_LAG_DAYS} days** earlier.")
    with right:
        st.subheader("What the model may not see")
        st.table(BANNED.set_index("Banned input"))
    st.subheader("Automated checks")
    checks = pd.concat([table("prelaunch_checks").assign(session="4: model"),
                        table("decision_checks").assign(session="5: decision")])
    passed = (checks["status"] == "pass").sum()
    st.markdown(f"**{passed} checks passed, {(checks['status'] == 'fail').sum()} failed** in the last recorded runs. "
                "They include recomputing 200 games' history by brute force, deleting all future games, and "
                "training on meaningless labels.")
    st.dataframe(checks[["session", "section", "check", "value", "status", "note"]], hide_index=True, key="checks")
    st.info("**What remains uncertain.** Price, platforms, genres and play modes are today's store values, not "
            "launch-day records. Prior hits also use today's review counts; the lag reduces lookahead but cannot "
            "prove it is zero.", icon=":material/info:")


def render() -> None:
    metrics = table("prelaunch_test_metrics").set_index("model").loc["logistic_regression"]
    st.title("Pre-launch hit prediction and leakage audit")
    st.markdown(f"Can we tell before release which paid games will reach {cfg.HIT_REVIEWS}+ reviews? The model uses "
                "only inputs that could be known before launch, measured from today's store data. It is trained on "
                "2015-2021 and was tested once on 2024.")
    a, b, c, d = st.columns(4)
    a.metric("PR-AUC, 2024", f"{metrics['pr_auc']:.3f}", f"{metrics['hit_rate']:.3f} by chance",
             delta_color="off", delta_arrow="off")
    b.metric("ROC-AUC, 2024", f"{metrics['roc_auc']:.3f}", "0.500 by chance",
             delta_color="off", delta_arrow="off")
    c.metric("Top-10% lift, 2024", f"{metrics['top_decile_lift']:.1f}x",
             f"{metrics['top_decile_precision']:.0%} of them are hits", delta_color="off", delta_arrow="off")
    d.metric("Hits found in the top 10%", f"{metrics['top_decile_recall']:.0%}",
             f"of {metrics['hits']:,.0f} hits", delta_color="off", delta_arrow="off")
    for tab, draw in zip(st.tabs(["Performance", "What drives it", "Leakage audit"]), (performance, drivers, audit)):
        with tab:
            draw()

"""Cached loaders and one chart style, shared by every page."""

import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as cfg

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
GRAY, INK, MUTED, GRID = "#c4c4c4", "#191919", "#666666", "#e6e6e6"
MODEL_NAMES = {"dummy": "Dummy", "logistic_regression": "Logistic regression", "lightgbm": "LightGBM"}


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(cfg.APP_DATA_DIR / f"{name}.csv")


@st.cache_data
def lock() -> dict:
    """The calibrator, tau* and payoff assumptions that were frozen before the 2024 test."""
    return json.loads(cfg.DECISION_SETTINGS_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_model() -> tuple:
    return joblib.load(cfg.APP_MODEL_PATH), joblib.load(cfg.DECISION_ARTIFACT_PATH)


def style(fig: go.Figure, title: str, x: str = "", y: str = "", height: int = 360) -> go.Figure:
    named = sum(bool(trace.name) and trace.showlegend is not False for trace in fig.data)
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": INK}, "x": 0, "xanchor": "left", "y": 0.97,
               "yanchor": "top"},
        height=height, margin={"l": 10, "r": 20, "t": 80 if named > 1 else 50, "b": 10}, paper_bgcolor="white",
        plot_bgcolor="white", font={"color": MUTED, "size": 12}, bargap=0.3, bargroupgap=0.06,
        hoverlabel={"bgcolor": "white", "font": {"color": INK}},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "title": None})
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True, ticklabelstandoff=6)
    if x:
        fig.update_xaxes(title=x)
    if y:
        fig.update_yaxes(title=y)
    return fig


def show(fig: go.Figure, data: pd.DataFrame, key: str) -> None:
    """A chart with its numbers one click away."""
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})
    with st.expander("Show the numbers"):
        st.dataframe(data, hide_index=True, key=f"{key}_data")


def bar(x, y, name: str = "", color: str = BLUE, horizontal: bool = False, fmt: str = ".1%", **extra) -> go.Bar:
    value, label = ("x", "y") if horizontal else ("y", "x")
    return go.Bar(x=x, y=y, name=name, marker={"color": color, "cornerradius": 4},
                  orientation="h" if horizontal else "v",
                  hovertemplate=f"%{{{label}}}: %{{{value}:{fmt}}}<extra>{name}</extra>", **extra)


def line(x, y, name: str = "", color: str = BLUE, fmt: str = ".1%", **extra) -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, mode="lines+markers", line={"color": color, "width": 2},
                      marker={"size": 8}, hovertemplate=f"%{{x}}: %{{y:{fmt}}}<extra>{name}</extra>", **extra)


def error_bars(value, low, high) -> dict:
    return {"type": "data", "symmetric": False, "array": high - value, "arrayminus": value - low,
            "color": MUTED, "thickness": 1.2, "width": 4}


def wilson(hits, games, z: float = 1.959964) -> tuple:
    """95% Wilson interval of a share."""
    p = hits / games
    centre = (p + z**2 / (2 * games)) / (1 + z**2 / games)
    half = z * np.sqrt(p * (1 - p) / games + z**2 / (4 * games**2)) / (1 + z**2 / games)
    return centre - half, centre + half


def share_gap(hits, games, base_hits, base_games) -> tuple:
    """Difference between two shares with Newcombe's 95% interval: (gap, low, high)."""
    p, q = hits / games, base_hits / base_games
    (p_low, p_high), (q_low, q_high) = wilson(hits, games), wilson(base_hits, base_games)
    return p - q, p - q - np.hypot(p - p_low, q_high - q), p - q + np.hypot(p_high - p, q - q_low)


def dots(value, low, high, labels, name: str = "", color: str = BLUE, fmt: str = ".1%", **extra) -> go.Scatter:
    """Horizontal dots with 95% intervals, for measures where a bar from zero would mislead."""
    return go.Scatter(
        x=value, y=labels, name=name, mode="markers", orientation="h", marker={"size": 9, "color": color},
        error_x=error_bars(value, low, high) | {"color": color, "width": 0}, customdata=np.column_stack([low, high]),
        hovertemplate=f"%{{y}}: %{{x:{fmt}}} (95% interval %{{customdata[0]:{fmt}}} to "
                      f"%{{customdata[1]:{fmt}}})<extra>{name}</extra>", **extra)


def money(usd: float) -> str:
    sign, size = "-" if usd < 0 else "", abs(usd)
    if size >= 999_500:
        return f"{sign}${size / 1e6:,.1f}M"
    return f"{sign}${size / 1e3:,.0f}k" if size >= 1000 else f"{sign}${size:,.0f}"


def feature_label(feature: str, value: float) -> str:
    """'mode_online_coop', 1 -> 'Online coop: yes'."""
    name = feature.replace("dev_", "developer_").replace("pub_", "publisher_")
    yes_no = feature.startswith(("genre_", "mode_")) or feature in ("mac", "linux")
    name = name.removeprefix("genre_").removeprefix("mode_").replace("_", " ")
    name = {"mac": "macOS", "linux": "Linux", "rpg": "RPG", "mmo": "MMO", "vr": "VR", "vr only": "VR only",
            "pvp": "PvP", "online pvp": "Online PvP"}.get(name, name[:1].upper() + name[1:])
    return f"{name}: {'yes' if value else 'no'}" if yes_no else f"{name}: {value:,.4g}"


def waterfall(features, values, shap, base: float, title: str, top: int = 9) -> go.Figure:
    """From the average game to this one, in log-odds: base value plus exact SHAP contributions."""
    shap = np.asarray(shap, float)
    order = np.argsort(-np.abs(shap), kind="stable")
    main, rest = [i for i in order[:top] if shap[i] != 0], order[top:]
    labels = [feature_label(features[i], values[i]) for i in main]
    steps = [shap[i] for i in main]
    if len(rest):
        labels.append(f"{len(rest)} other inputs")
        steps.append(shap[rest].sum())
    ends = base + np.cumsum(steps)
    starts, total = np.append(base, ends)[:-1], base + shap.sum()
    path = np.append(base, ends)
    pad = 0.18 * max(np.ptp(path), 0.5)  # room for the value labels
    fig = go.Figure(go.Bar(
        orientation="h", y=labels, x=steps, base=starts, text=[f"{s:+.2f}" for s in steps], textposition="outside",
        marker={"color": [BLUE if s > 0 else RED for s in steps], "cornerradius": 4}, cliponaxis=False,
        hovertemplate="%{y}: %{text} log-odds<extra></extra>"))
    for name, value in (("Average Train game", base), ("This game", total)):
        fig.add_trace(go.Scatter(
            x=[value], y=[name], mode="markers+text", text=[f"  {value:+.2f} = {1 / (1 + np.exp(-value)):.1%}  "],
            textposition="middle left" if value > path.mean() else "middle right",
            marker={"size": 11, "color": INK, "symbol": "diamond"}, hoverinfo="skip"))
    style(fig, title, x="calibrated log-odds of a hit", height=130 + 30 * (len(steps) + 2))
    fig.update_layout(margin={"t": 50}, showlegend=False)
    fig.update_xaxes(range=[path.min() - pad, path.max() + pad])
    fig.update_yaxes(categoryorder="array", showgrid=False,
                     categoryarray=["This game", *labels[::-1], "Average Train game"])
    return fig

"""Score a hypothetical launch, and see how the deal terms move tau* and past payoffs."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as cfg
from src.decision import apply_calibrator, break_even, game_payoffs, linear_contributions
from views.common import BLUE, GRAY, MUTED, ORANGE, line, load_model, lock, money, show, style, table, waterfall

YEARS = {"2023": "decision_validation_predictions", "2024": "test_predictions"}
MODES = {"mode_single_player": "Single-player", "mode_multi_player": "Multi-player", "mode_pvp": "PvP",
         "mode_online_pvp": "Online PvP", "mode_coop": "Co-op", "mode_online_coop": "Online co-op",
         "mode_split_screen": "Split screen", "mode_vr": "VR supported", "mode_vr_only": "VR only"}
PLATFORMS = {"mac": "macOS", "linux": "Linux"}
STUDIOS = {"dev": "Developer", "pub": "Publisher"}
# A typical indie launch. Crowding: the medians of 2015-2023 releases.
START = {"list_price": 19.99, "crowding_same_day": 1.4, "crowding_prior_14d": 1.1,
         "dev_prior_games": 1, "dev_prior_hits": 0, "pub_prior_games": 5, "pub_prior_hits": 1,
         "genres": ["genre_adventure", "genre_indie"], "modes": ["mode_single_player"], "platforms": []}


# ---------------------------------------------------------------- maths, no Streamlit widgets

def rate_vs_market(games: int, hits: int, market: float) -> float:
    """The pipeline's smoothed studio hit rate, divided by the market's (1 = no evidence)."""
    k = cfg.HISTORY_PRIOR_GAMES
    return (hits + k * market) / (games + k) / market


def score(row: dict) -> tuple[float, pd.Series, float]:
    """Calibrated probability, exact SHAP values in log-odds, and their base value."""
    model, artifact = load_model()
    frame = pd.DataFrame([row])[list(cfg.PRELAUNCH_FEATURES)]
    p = apply_calibrator(artifact["calibrator"], model.predict_proba(frame)[:, 1])[0]
    values, base = linear_contributions(model, artifact["shap_centre"], frame, artifact["calibrator"])
    return float(p), values.iloc[0], base


def deal_gain(stake: float, publisher: float, realised: float, owners: float) -> float:
    """Profit on a median hit: the publisher's net receipts minus the stake. Can be negative."""
    payoff = lock()["payoff"]
    gross = payoff["median_hit_gross_proxy_usd"] * owners / payoff["owners_per_review_assumption"]
    return gross * payoff["steam_net_share"] * realised * publisher - stake


def replay(year: str, gain: float, loss: float, threshold: float) -> dict:
    """Net payoff of signing every past game at or above the threshold."""
    games = table(YEARS[year])
    signed = games["p_calibrated"] >= threshold
    return {"games": len(games), "signed": int(signed.sum()), "hits": int(games.loc[signed, "hit"].sum()),
            "net": float(game_payoffs(games["hit"], signed, gain, loss).sum())}


# ---------------------------------------------------------------- inputs

def fill(values: dict) -> None:
    for name, value in values.items():
        st.session_state[f"sim_{name}"] = value


def load_case() -> None:
    """Copy a real 2023 game into the form."""
    appid = st.session_state["sim_case"]
    if appid is None:
        st.session_state["sim_loaded"] = None
        fill(START)
        return
    rows = table("decision_case_shap").query("appid == @appid").drop_duplicates("feature")
    row = rows.set_index("feature")["value"].to_dict()
    counts = [f"{s}_prior_{what}" for s in STUDIOS for what in ("games", "hits")]
    fill({"list_price": row["list_price"], "crowding_same_day": row["crowding_same_day"],
          "crowding_prior_14d": row["crowding_prior_14d"], **{c: int(row[c]) for c in counts},
          "genres": [g for g in cfg.PRELAUNCH_GENRES if row[g]], "modes": [m for m in MODES if row[m]],
          "platforms": [p for p in PLATFORMS if row[p]]})
    st.session_state["sim_loaded"] = row


def zero_weight() -> set[str]:
    """Inputs the L1 penalty removed: changing them cannot move the prediction."""
    model, _ = load_model()
    names, coefs = model[0].get_feature_names_out(), model[-1].coef_[0]
    return {f for f in cfg.PRELAUNCH_FEATURES
            if all(c == 0 for n, c in zip(names, coefs)
                   if n.split("__", 1)[1] == f or (f.startswith("release_") and f"__{f}_" in n))}


def game_form() -> dict:
    if "sim_list_price" not in st.session_state:  # first visit, or back from another page
        st.session_state["sim_loaded"] = None
        fill(START)
    cases = table("decision_cases").drop_duplicates("appid").set_index("appid")["name"]
    st.selectbox("Start from", [None, *cases.index], key="sim_case", on_change=load_case,
                 format_func=lambda a: "A blank launch" if a is None else f"{cases[a]} (2023)")
    unused = zero_weight()

    def option(names):
        return lambda f: names[f] + (" (no weight)" if f in unused else "")

    st.number_input("List price (USD)", 0.49, 99.99, step=1.0, key="sim_list_price")
    st.multiselect("Genres", list(cfg.PRELAUNCH_GENRES), key="sim_genres", format_func=option(cfg.PRELAUNCH_GENRES))
    st.multiselect("Play modes", list(MODES), key="sim_modes", format_func=option(MODES))
    st.multiselect("Platforms besides Windows", list(PLATFORMS), key="sim_platforms", format_func=option(PLATFORMS))
    for studio, name in STUDIOS.items():
        left, right = st.columns(2)
        left.number_input(f"{name}: earlier games", 0, 500, step=1, key=f"sim_{studio}_prior_games",
                          help=f"Paid Steam games released at least {cfg.HISTORY_LAG_DAYS} days before launch.")
        right.number_input(f"{name}: of those, hits", 0, 500, step=1, key=f"sim_{studio}_prior_hits",
                           help=f"Games with {cfg.HIT_REVIEWS}+ reviews.")
    left, right = st.columns(2)
    left.number_input("Rivals the same day", 0.0, 6.0, step=0.1, key="sim_crowding_same_day",
                      help="Relative to the average day of the past year: 1 = typical pace.")
    right.number_input("Rivals in the prior 14 days", 0.0, 3.0, step=0.1, key="sim_crowding_prior_14d",
                       help="Relative to the average pace of the past year: 1 = typical pace.")
    return read_form()


def read_form() -> dict:
    state, market = st.session_state, float(table(YEARS["2023"])["hit"].mean())
    loaded = state.get("sim_loaded") or {}
    row = {f: float(f in state["sim_genres"]) for f in cfg.PRELAUNCH_GENRES}
    row |= {f: float(f in state["sim_modes"]) for f in MODES}
    row |= {f: float(f in state["sim_platforms"]) for f in PLATFORMS}
    row |= {f: float(state[f"sim_{f}"]) for f in ("list_price", "crowding_same_day", "crowding_prior_14d")}
    # Neither has any weight in the model, so the form does not ask for them.
    row |= {"release_month": int(loaded.get("release_month", 10)),
            "release_weekday": int(loaded.get("release_weekday", 3))}
    for studio, name in STUDIOS.items():
        games, hits = state[f"sim_{studio}_prior_games"], state[f"sim_{studio}_prior_hits"]
        if hits > games:
            st.warning(f"{name}: hits cannot exceed games, so {games} is used.")
            hits = games
        keys = (f"{studio}_prior_games", f"{studio}_prior_hits", f"{studio}_hit_rate_vs_market")
        same = loaded and (loaded[keys[0]], loaded[keys[1]]) == (games, hits)
        # An unedited real game keeps its recorded rate; otherwise the 2023 market is the reference.
        row |= dict(zip(keys, (games, hits, loaded[keys[2]] if same else rate_vs_market(games, hits, market))))
    return row


# ---------------------------------------------------------------- output

def deal_form() -> tuple[float, float]:
    payoff = lock()["payoff"]
    mode = st.radio("Set the payoff by", ["Deal terms", "Gain-to-loss ratio"], horizontal=True, key="sim_mode",
                    help="Stake and shares already determine the ratio, so choose one way to set it.")
    a, b, c, d = st.columns(4)
    stake = a.slider("Stake, lost on a flop (USD thousands)", 10, 300, int(payoff["stake_usd"] / 1000), 5,
                     key="sim_stake") * 1000.0
    if mode == "Gain-to-loss ratio":
        ratio = b.slider("Gain on a hit / loss on a flop", 0.25, 15.0, 2.0, 0.25, key="sim_ratio")
        return ratio * stake, stake
    publisher = b.slider("Publisher's share (%)", 10, 100, round(payoff["publisher_share"] * 100), 5,
                         key="sim_publisher") / 100
    realised = c.slider("Price kept after discounts, refunds, tax (%)", 20, 100,
                        round(payoff["realised_price_share"] * 100), 5, key="sim_realised") / 100
    owners = d.slider("Owners per review (assumed)", 10, 130, payoff["owners_per_review_assumption"], 5,
                      key="sim_owners", help="Uncalibrated. Three PC disclosures gave 28, 48 and 123.")
    return deal_gain(stake, publisher, realised, owners), stake


def payoff_section(gain: float, loss: float, tau: float) -> None:
    locked = lock()["payoff"]
    if tau >= 1:
        st.error("Even a hit does not repay this stake, so no probability is high enough: **sign nothing**. "
                 "Lower the stake or raise the shares.", icon=":material/block:")
    a, b, c, d = st.columns(4)
    a.metric("Break-even threshold tau*", f"{tau:.3f}" if tau < 1 else "none",
             f"{lock()['tau_star']:.3f} when locked", delta_color="off", delta_arrow="off")
    b.metric("Profit on a hit", money(gain), f"{gain / loss:.2f} per dollar at risk",
             delta_color="off", delta_arrow="off")
    for column, year in ((c, "2023"), (d, "2024")):
        past = replay(year, gain, loss, tau)
        rate = f", {past['hits'] / past['signed']:.0%} hits" if past["signed"] else ""
        column.metric(f"Net payoff proxy, {year}", money(past["net"]), f"{past['signed']:,} signed{rate}",
                      delta_color="off", delta_arrow="off")
    base = np.isclose(gain, locked["gain_hit_usd"]) and loss == locked["loss_flop_usd"]
    if base:
        saved = {y: table(f"{p}policies").set_index("policy").loc["calibrated, tau*"]
                 for y, p in (("2023", "decision_"), ("2024", "decision_test_"))}
        st.caption(" ".join(f"{y} 95% interval: {money(r['net_payoff_low'])} to {money(r['net_payoff_high'])}."
                            for y, r in saved.items()).replace("$", "\\$") + " These are the locked, published terms.")
    else:
        st.caption("Point estimates only: intervals were computed for the locked terms, not for these. Scores for 2024 "
                   "are stored to four decimals, so a few borderline games may switch sides.")

    ratios = np.unique(np.append(np.geomspace(0.25, 15, 40), max(gain / loss, 0.25)))
    rows = [{"year": y, "gain_loss_ratio": r, "tau": break_even(r, 1.0),
             **replay(y, r * loss, loss, break_even(r, 1.0))} for y in YEARS for r in ratios]
    curve = pd.DataFrame(rows)
    fig = go.Figure()
    for year, color in (("2023", GRAY), ("2024", BLUE)):
        part = curve[curve["year"] == year]
        fig.add_trace(line(part["gain_loss_ratio"], part["net"] / 1e6, year, color, ",.1f"))
    fig.update_traces(mode="lines")
    if gain > 0:
        fig.add_vline(x=float(gain / loss), line={"color": ORANGE, "width": 2})
        fig.add_annotation(x=float(np.log10(gain / loss)), y=1, yref="paper", text="your terms", showarrow=False,
                           xanchor="left", xshift=5, font={"color": MUTED})
    style(fig, "Net payoff at this stake when tau* follows the ratio", "gain on a hit / loss on a flop (log scale)",
          "USD millions (proxy)")
    ticks = [0.25, 0.5, 1, 2, 4, 8, 15]
    fig.update_xaxes(type="log", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks])
    show(fig, curve, "sim_curve")
    st.caption("tau* always comes from the terms. There is no slider to tune the threshold itself, because that "
               "would mean fitting it to the 2024 test set. A flop returns nothing, and every hit is worth the "
               "median hit.")


def render() -> None:
    st.title("Launch simulator")
    st.markdown("Describe a launch to get its calibrated chance of becoming a hit, then change the deal terms to see "
                "whether signing it makes sense and how the same rule would have done in past years.")
    st.subheader("1. The deal")
    gain, loss = deal_form()
    tau = break_even(gain, loss)
    payoff_section(gain, loss, tau)

    st.subheader("2. The game")
    left, right = st.columns([2, 3])
    with left:
        row = game_form()
    p, values, base = score(row)
    with right:
        a, b, c = st.columns(3)
        a.metric("Calibrated chance of a hit", f"{p:.1%}", f"threshold {tau:.1%}" if tau < 1 else "no threshold",
                 delta_color="off", delta_arrow="off")
        b.metric("Decision", "Sign" if p >= tau else "Pass")
        c.metric("Expected payoff if signed", money(p * gain - (1 - p) * loss))
        features = list(values.index)
        fig = waterfall(features, [row[f] for f in features], values.to_numpy(), base, "Why: exact SHAP contributions")
        show(fig, pd.DataFrame({"feature": features, "value": [float(row[f]) for f in features],
                                "shap_log_odds": values.to_numpy()}), "sim_waterfall")
        st.caption(f"A hit is {cfg.HIT_REVIEWS}+ reviews, not a sales figure. Studio records are compared with the "
                   "2023 market, as for a game launching at the end of 2024. Release month and weekday have no weight "
                   "in the model, so they are not asked for. Changing an input shows what the model associates with "
                   "it, not what would happen: raising the price does not create a hit.")

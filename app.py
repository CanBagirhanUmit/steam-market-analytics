"""Streamlit entry point: navigation only. The app reads committed files in outputs/ and nothing else.

Usage (from the project root):
    .venv/Scripts/python.exe -m streamlit run app.py
"""

import streamlit as st

from views import market, policy, prediction, sales, simulator

st.set_page_config(page_title="Steam Market Analytics", page_icon=":material/monitoring:", layout="wide")

st.navigation([
    st.Page(market.render, title="Market & Retention", icon=":material/storefront:", default=True),
    st.Page(sales.render, title="Sales Proxy & Cyberpunk", icon=":material/sell:", url_path="sales"),
    st.Page(prediction.render, title="Hit Prediction & Leakage", icon=":material/query_stats:",
            url_path="prediction"),
    st.Page(policy.render, title="Calibration & Policy", icon=":material/balance:", url_path="policy"),
    st.Page(simulator.render, title="Launch Simulator", icon=":material/tune:", url_path="simulator"),
]).run()

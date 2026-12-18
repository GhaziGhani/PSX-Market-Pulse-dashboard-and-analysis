"""PSX Market Pulse — Streamlit dashboard entry point (navigation, sidebar, theme).

Run:  python -m streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime

import streamlit as st

import ui

st.set_page_config(page_title="PSX Market Pulse", page_icon=":material/monitoring:", layout="wide")
ui.inject_css()
ui.keep_state()

pages = {
    "Markets": [
        st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("views/equities.py", title="Stocks & ETFs", icon=":material/candlestick_chart:"),
        st.Page("views/horizons.py", title="Long-term returns", icon=":material/timeline:"),
        st.Page("views/movers.py", title="Top movers", icon=":material/trending_up:"),
    ],
    "Analytics": [
        st.Page("views/pca.py", title="Risk factors (PCA)", icon=":material/scatter_plot:"),
    ],
    "Fixed income": [
        st.Page("views/bonds.py", title="Bonds", icon=":material/account_balance:"),
        st.Page("views/rates.py", title="Interest rates", icon=":material/percent:"),
    ],
    "Reference": [
        st.Page("views/directory.py", title="Directory", icon=":material/list_alt:"),
    ],
}
nav = st.navigation(pages, position="sidebar")
st.logo("assets/logo.svg", size="large", icon_image="assets/icon.svg")

with st.sidebar:
    st.divider()
    st.toggle("Live updates", key="live_mode", help="Re-fetch live prices on a timer.")
    if st.session_state.get("live_mode"):
        st.session_state.setdefault("live_interval", "1 min")
        st.segmented_control("Every", ["30s", "1 min", "5 min"], key="live_interval")
    if st.button("Refresh data", icon=":material/refresh:", width="stretch"):
        st.session_state["refresh_bust"] = ui.bust() + 1
        st.cache_data.clear()
    st.caption(f"Updated {datetime.now():%H:%M:%S} · Data: PSX via psxdata  \n"
               "REST API: [localhost:8000/docs](http://localhost:8000/docs)")

nav.run()

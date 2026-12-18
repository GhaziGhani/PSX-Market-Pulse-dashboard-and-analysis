"""Directory: every PSX-listed stock and ETF."""

from __future__ import annotations

import streamlit as st

import ui

ui.page_header("Directory", "Every stock and ETF listed on PSX, with its sector.", eyebrow="Reference")

catalog = ui.load_catalog()
with st.container(border=True):
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    query = a.text_input("Search", placeholder="Symbol, company or sector", key="dir_q")
    kind = b.segmented_control("Show", ["All", "Stocks", "ETFs", "GEM board"], default="All", key="dir_kind") or "All"

view = catalog
if kind == "ETFs":
    view = view[view["is_etf"].fillna(False)]
elif kind == "Stocks":
    view = view[~view["is_etf"].fillna(False)]
elif kind == "GEM board":
    view = view[view["is_gem"].fillna(False)]
if query.strip():
    q = query.strip().lower()
    view = view[
        view["symbol"].str.lower().str.contains(q, regex=False, na=False)
        | view["name"].str.lower().str.contains(q, regex=False, na=False)
        | view["sector_name"].str.lower().str.contains(q, regex=False, na=False)
    ]

st.caption(f"Showing {len(view):,} of {len(catalog):,} symbols")
st.dataframe(
    view,
    hide_index=True,
    width="stretch",
    height=560,
    column_config={
        "symbol": st.column_config.TextColumn("Symbol", width="small", pinned=True),
        "name": st.column_config.TextColumn("Company", width="large"),
        "sector_name": st.column_config.TextColumn("Sector", width="medium"),
        "is_etf": st.column_config.CheckboxColumn("ETF", width="small"),
        "is_gem": st.column_config.CheckboxColumn("GEM", width="small"),
    },
)

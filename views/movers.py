"""Top movers: best performing PSX stocks for a day, month, year or custom range."""

from __future__ import annotations

from datetime import date, timedelta

import altair as alt
import streamlit as st

import ui

ui.page_header(
    "Top movers",
    "The best performing PSX stocks today (All-Share index) or over a period (largest KSE-100 companies).",
    eyebrow="Equities",
)

PERIODS = {"Today": "day", "1 month": "month", "1 year": "year", "Custom": "custom"}

with st.container(border=True):
    a, b, c = st.columns([2, 1, 1], vertical_alignment="bottom")
    label = a.segmented_control("Period", list(PERIODS), default="Today", key="mv_period") or "Today"
    period = PERIODS[label]
    top_n = b.select_slider("Show top", options=[5, 10, 15, 20, 30], value=15, key="mv_top")
    universe = c.selectbox("From the largest", [15, 30, 50, 100], index=1, key="mv_universe",
                           disabled=period == "day", format_func=lambda n: f"{n} KSE-100 companies")
    start_s = end_s = None
    if period == "custom":
        d1, d2 = st.columns(2)
        start_s = d1.date_input("From", value=date.today() - timedelta(days=90), key="mv_start").isoformat()
        end_s = d2.date_input("To", value=date.today(), key="mv_end").isoformat()


def body() -> None:
    try:
        with st.spinner("Ranking PSX stocks…"):
            top = ui.load_top_performers(period, start_s, end_s, universe, top_n, ui.live_mode(), ui.bust())
    except Exception as exc:
        st.error(f"Couldn't load rankings: {exc}")
        return
    if top.empty:
        st.warning("No performance data for this period.")
        return

    ret = "change_pct" if period == "day" else "total_ret_%"
    data = top.assign(direction=top[ret].ge(0).map({True: "Gain", False: "Loss"}))
    chart = (
        alt.Chart(data, title=f"Top {len(top)} — {label.lower()} return")
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(f"{ret}:Q", title="Return (%)"),
            color=(alt.Color(f"{ret}:Q", title=None, legend=None, scale=alt.Scale(range=["#9ad7a6", "#087a1c"]))
                   if (top[ret] >= 0).all() else
                   alt.Color("direction:N", title=None,
                             scale=alt.Scale(domain=["Gain", "Loss"], range=[ui.GOOD, ui.CRITICAL]))),
            y=alt.Y("symbol:N", sort="-x", title=None),
            tooltip=[alt.Tooltip(c, title=t) for c, t in (("symbol:N", "Symbol"), ("name:N", "Name"))]
            + [alt.Tooltip(f"{ret}:Q", title="Return", format="+.2f")],
        )
    )
    text = chart.mark_text(align="left", dx=4, fontSize=11, color=ui.TEXT_2).encode(
        text=alt.Text(f"{ret}:Q", format="+.1f"))
    ui.chart((chart + text).properties(height=max(220, 26 * len(top))))

    cfg = {
        "symbol": st.column_config.TextColumn("Symbol", pinned=True),
        "name": st.column_config.TextColumn("Company"),
        "current": st.column_config.NumberColumn("Price", format="%.2f"),
        "ldcp": st.column_config.NumberColumn("Prev close", format="%.2f"),
        "change": st.column_config.NumberColumn("Change", format="%+.2f"),
        "change_pct": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
        "volume": st.column_config.NumberColumn("Volume", format="localized"),
        "market_cap_m": st.column_config.NumberColumn("Market cap (PKR m)", format="localized"),
        "close": st.column_config.NumberColumn("Last", format="%.2f"),
        "total_ret_%": st.column_config.NumberColumn("Total return", format="%+.2f%%"),
        "annual_ret_%": st.column_config.NumberColumn("Annualised", format="%+.2f%%"),
        "volatility_%": st.column_config.NumberColumn("Volatility", format="%.2f%%"),
        "period_high": st.column_config.NumberColumn("High", format="%.2f"),
        "period_low": st.column_config.NumberColumn("Low", format="%.2f"),
        "ma_signal": st.column_config.TextColumn("Trend"),
        "start_date": st.column_config.TextColumn("From"),
        "end_date": st.column_config.TextColumn("To"),
    }
    st.dataframe(ui.color_returns(top, ["change", "change_pct", "total_ret_%", "annual_ret_%"]),
                 hide_index=True, width="stretch", column_config=cfg)


ui.run_live(body)

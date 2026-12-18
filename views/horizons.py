"""Long-term returns: 5, 10 and 15-year horizons for the chosen assets."""

from __future__ import annotations

from datetime import date

import altair as alt
import streamlit as st

import ui
from analysis import build_equal_weight_index, compare_horizons

ui.page_header(
    "Long-term returns",
    "How the assets chosen on the Stocks & ETFs page performed over 5, 10 and 15 years.",
    eyebrow="Equities",
)

_, names, labels = ui.catalog_maps()
etfs = st.session_state.get("sel_etfs", ui.DEFAULT_ETFS)
stocks = st.session_state.get("sel_stocks", ui.DEFAULT_STOCKS)
small = st.session_state.get("sel_small_cap", True)
symbols = list(dict.fromkeys(etfs + stocks + (ui.SMALL_CAP_BASKET if small else [])))

if not symbols:
    st.info("Choose assets on the Stocks & ETFs page first.")
    st.page_link("views/equities.py", label="Go to Stocks & ETFs", icon=":material/candlestick_chart:")
    st.stop()

st.caption(
    "PSX's daily history usually goes back about 10 years, and newer ETFs start at their listing date, "
    "so a 15-year horizon often covers less. **Years available** shows the real span."
)

end = date.today()
start = date(end.year - 15, end.month, min(end.day, 28))
with st.spinner("Loading up to 15 years of history…"):
    raw = ui.load_history(tuple(symbols), start.isoformat(), end.isoformat(), ui.bust())

frames = {s: raw[s] for s in etfs + stocks if s in raw}
if small:
    basket = {s: raw[s] for s in ui.SMALL_CAP_BASKET if s in raw and len(raw[s]) >= 2}
    if basket:
        frames["SMALL_CAP_IDX"] = build_equal_weight_index(basket)

comp = compare_horizons(frames, horizons=(5, 10, 15))
if comp.empty:
    st.warning("Not enough history for these assets.")
    st.stop()
comp.insert(1, "name", comp["symbol"].map(lambda s: names.get(s, s)))

metric_labels = {
    "annual_ret_%": "Annualised return",
    "total_ret_%": "Total return",
    "volatility_%": "Volatility",
}
metric = st.segmented_control("Measure", list(metric_labels), default="annual_ret_%",
                              format_func=metric_labels.get, key="horizon_metric") or "annual_ret_%"

horizons = ["5Y", "10Y", "15Y"]
bar = (
    alt.Chart(comp, title=f"{metric_labels[metric]} by horizon")
    .mark_bar(cornerRadiusEnd=4)
    .encode(
        x=alt.X("symbol:N", title=None, sort=list(frames), axis=alt.Axis(labelAngle=0, labelExpr="datum.value == 'SMALL_CAP_IDX' ? 'Small-cap idx' : datum.value")),
        xOffset=alt.XOffset("horizon:N", sort=horizons),
        y=alt.Y(f"{metric}:Q", title=f"{metric_labels[metric]} (%)"),
        color=alt.Color("horizon:N", title=None, sort=horizons, scale=ui.color_scale(horizons)),
        tooltip=[
            alt.Tooltip("symbol:N", title="Symbol"),
            alt.Tooltip("name:N", title="Name"),
            alt.Tooltip("horizon:N", title="Horizon"),
            alt.Tooltip("years_available:Q", title="Years available"),
            alt.Tooltip("annual_ret_%:Q", title="Annualised", format="+.2f"),
            alt.Tooltip("total_ret_%:Q", title="Total", format="+.2f"),
            alt.Tooltip("volatility_%:Q", title="Volatility", format=".2f"),
        ],
    )
    .properties(height=380)
)
ui.chart(bar)

st.dataframe(
    ui.color_returns(comp, ["total_ret_%", "annual_ret_%"]),
    hide_index=True,
    width="stretch",
    column_config={
        "symbol": st.column_config.TextColumn("Symbol", pinned=True),
        "name": st.column_config.TextColumn("Name"),
        "horizon": st.column_config.TextColumn("Horizon"),
        "actual_start": st.column_config.TextColumn("From"),
        "actual_end": st.column_config.TextColumn("To"),
        "years_available": st.column_config.NumberColumn("Years available", format="%.1f"),
        "total_ret_%": st.column_config.NumberColumn("Total return", format="%+.2f%%"),
        "annual_ret_%": st.column_config.NumberColumn("Annualised", format="%+.2f%%"),
        "daily_std_%": st.column_config.NumberColumn("Daily σ", format="%.2f%%"),
        "volatility_%": st.column_config.NumberColumn("Volatility", format="%.2f%%"),
        "price_std": st.column_config.NumberColumn("Price σ", format="%.2f"),
        "period_high": st.column_config.NumberColumn("High", format="%.2f"),
        "period_low": st.column_config.NumberColumn("Low", format="%.2f"),
    },
)

"""Stocks & ETFs: compare performance, risk and trend for chosen assets."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import ui
from analysis import build_equal_weight_index, compute_metrics, compute_series_analytics, run_checks


def controls(etf_list: list[str], stock_list: list[str], labels: dict[str, str]) -> None:
    st.session_state.setdefault("sel_etfs", [s for s in ui.DEFAULT_ETFS if s in etf_list])
    st.session_state.setdefault("sel_stocks", [s for s in ui.DEFAULT_STOCKS if s in stock_list])
    st.session_state.setdefault("sel_small_cap", True)
    st.session_state.setdefault("window", "1Y")

    with st.container(border=True):
        a, b = st.columns(2)
        a.multiselect("ETFs", etf_list, key="sel_etfs", max_selections=ui.MAX_SERIES - 1,
                      format_func=lambda s: labels.get(s, s), placeholder="Choose ETFs")
        b.multiselect("Stocks", stock_list, key="sel_stocks", max_selections=ui.MAX_SERIES,
                      format_func=lambda s: labels.get(s, s), placeholder="Choose stocks")
        w, t = st.columns([3, 1], vertical_alignment="center")
        w.segmented_control("Time window", [*ui.WINDOWS, "Custom"], key="window", label_visibility="collapsed")
        t.toggle("Small-cap index", key="sel_small_cap",
                 help="Equal-weighted index of TSPL, FPRM, DEL, 786 and BFMOD (PSX has no small-cap ETF).")
        if st.session_state.get("window") == "Custom":
            start, end = ui.window_dates()
            st.date_input("Custom range", value=(start, end), key="custom_range")


def growth_chart(frames: dict[str, pd.DataFrame], title: str, names: dict[str, str]) -> alt.Chart | None:
    rows = []
    for sym, df in frames.items():
        base = float(df["close"].iloc[0])
        if base > 0:
            rows.append(pd.DataFrame({"date": df["date"], "symbol": sym, "name": names.get(sym, sym),
                                      "value": df["close"] / base * 100.0}))
    if not rows:
        return None
    data = pd.concat(rows, ignore_index=True)
    domain = list(frames)
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(data, title=title)
    lines = base.mark_line().encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("value:Q", title="Growth of 100", scale=alt.Scale(zero=False)),
        color=alt.Color("symbol:N", title=None, scale=ui.color_scale(domain)),
    )
    last = data.sort_values("date").groupby("symbol").tail(1)
    labels = alt.Chart(last).mark_text(align="left", dx=6, fontSize=11, color=ui.TEXT).encode(
        x="date:T", y="value:Q", text="symbol:N") if len(domain) <= 4 else None
    rule = base.mark_rule(color="#b5bac1").encode(x="date:T").transform_filter(hover)
    pts = base.mark_point(size=70).encode(
        x="date:T", y="value:Q",
        color=alt.Color("symbol:N", title=None, scale=ui.color_scale(domain)),
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("symbol:N", title="Symbol"),
                 alt.Tooltip("name:N", title="Name"), alt.Tooltip("value:Q", title="Growth of 100", format=".1f")],
    ).add_params(hover)
    layers = lines + rule + pts
    if labels is not None:
        layers = layers + labels
    return layers.properties(height=360)


METRIC_COLUMNS = {
    "symbol": st.column_config.TextColumn("Symbol", width="small", pinned=True),
    "name": st.column_config.TextColumn("Name", width="medium"),
    "category": st.column_config.TextColumn("Type", width="small"),
    "close": st.column_config.NumberColumn("Last", format="%.2f"),
    "total_ret_%": st.column_config.NumberColumn("Total return", format="%+.2f%%"),
    "annual_ret_%": st.column_config.NumberColumn("Annualised", format="%+.2f%%"),
    "volatility_%": st.column_config.NumberColumn("Volatility", format="%.2f%%",
                                                  help="Annualised standard deviation of daily returns"),
    "last_daily_ret_%": st.column_config.NumberColumn("Last day", format="%+.2f%%"),
    "avg_hl_spread_%": st.column_config.NumberColumn("Avg day range", format="%.2f%%"),
    "period_high": st.column_config.NumberColumn("High", format="%.2f"),
    "period_low": st.column_config.NumberColumn("Low", format="%.2f"),
    "sma_20": st.column_config.NumberColumn("SMA 20", format="%.2f"),
    "sma_50": st.column_config.NumberColumn("SMA 50", format="%.2f"),
    "ma_signal": st.column_config.TextColumn("Trend", width="small"),
}


def deep_dive(sym: str, df: pd.DataFrame, row: pd.Series, label: str) -> None:
    analytics = compute_series_analytics(df)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last close", ui.fmt_num(row["close"]), ui.fmt_pct(row["last_daily_ret_%"], signed=True) + " last day",
              border=True)
    m2.metric("Annualised return", ui.fmt_pct(row["annual_ret_%"], signed=True),
              f"{ui.fmt_pct(row['total_ret_%'], signed=True)} total", delta_color="off", delta_arrow="off", border=True)
    m3.metric("Volatility", ui.fmt_pct(row["volatility_%"]), f"daily σ {row['daily_std_%']:.2f}%",
              delta_color="off", delta_arrow="off", border=True)
    m4.metric("Trend", row["ma_signal"], f"High {ui.fmt_num(row['period_high'])} · Low {ui.fmt_num(row['period_low'])}",
              delta_color="off", delta_arrow="off", border=True)

    melt = analytics[["date", "close", "sma_20", "sma_50"]].melt("date", var_name="series", value_name="price")
    melt["series"] = melt["series"].map({"close": "Close", "sma_20": "SMA 20", "sma_50": "SMA 50"})
    domain = ["Close", "SMA 20", "SMA 50"]
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(melt, title=f"{label} — price and moving averages")
    price = base.mark_line().encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("price:Q", title="Price (PKR)", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None, scale=ui.color_scale(domain)),
        strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=domain, range=[[1, 0], [5, 3], [2, 2]]),
                                  legend=None),
    )
    wide = alt.Chart(analytics)
    selectors = wide.mark_point(size=200).encode(x="date:T", opacity=alt.value(0)).add_params(hover)
    rule = wide.mark_rule(color="#b5bac1").encode(
        x="date:T",
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("close:Q", title="Close", format=".2f"),
                 alt.Tooltip("sma_20:Q", title="SMA 20", format=".2f"),
                 alt.Tooltip("sma_50:Q", title="SMA 50", format=".2f")],
    ).transform_filter(hover)
    ui.chart((price + selectors + rule).properties(height=340))

    c1, c2 = st.columns(2, gap="large")
    with c1:
        vol = analytics.dropna(subset=["rolling_vol_20_%"])
        if vol.empty:
            st.info("Rolling volatility needs at least 20 trading days; pick a longer window.")
        else:
            ui.chart(
                alt.Chart(vol, title="20-day rolling volatility (annualised)")
                .mark_line(color=ui.SERIES[1])
                .encode(x=alt.X("date:T", title=None), y=alt.Y("rolling_vol_20_%:Q", title="Volatility (%)"),
                        tooltip=[alt.Tooltip("date:T", title="Date"),
                                 alt.Tooltip("rolling_vol_20_%:Q", title="Volatility", format=".2f")])
                .properties(height=240)
            )
    with c2:
        rets = analytics.dropna(subset=["daily_ret_%"]).assign(
            direction=lambda d: d["daily_ret_%"].ge(0).map({True: "Up", False: "Down"}))
        ui.chart(
            alt.Chart(rets, title="Daily returns")
            .mark_bar(cornerRadiusEnd=0)
            .encode(x=alt.X("date:T", title=None), y=alt.Y("daily_ret_%:Q", title="Return (%)"),
                    color=alt.Color("direction:N", title=None,
                                    scale=alt.Scale(domain=["Up", "Down"], range=[ui.GOOD, ui.CRITICAL])),
                    tooltip=[alt.Tooltip("date:T", title="Date"),
                             alt.Tooltip("daily_ret_%:Q", title="Return", format="+.2f")])
            .properties(height=240)
        )


def day_view(assets: dict[str, pd.DataFrame], cats: dict[str, str], names: dict[str, str]) -> None:
    """Last trading day vs the one before: change, range and volume."""
    rows = []
    for sym, df in assets.items():
        last, prev = df.iloc[-1], df.iloc[-2]
        rows.append({
            "symbol": sym,
            "name": names.get(sym, sym),
            "category": cats[sym],
            "date": pd.Timestamp(last["date"]).date(),
            "prev_close": float(prev["close"]),
            "close": float(last["close"]),
            "change": float(last["close"] - prev["close"]),
            "change_%": float((last["close"] / prev["close"] - 1) * 100),
            "high": float(last["high"]),
            "low": float(last["low"]),
            "range_%": float((last["high"] - last["low"]) / last["low"] * 100) if last["low"] else None,
            "volume": float(last["volume"]) if "volume" in df and pd.notna(last.get("volume")) else None,
        })
    day = pd.DataFrame(rows).sort_values("change_%", ascending=False)
    day_date = max(day["date"])
    best, worst = day.iloc[0], day.iloc[-1]
    up, down = int((day["change_%"] > 0).sum()), int((day["change_%"] < 0).sum())
    short = {"SMALL_CAP_IDX": "Small-cap idx"}
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best today", short.get(best["symbol"], best["symbol"]), ui.fmt_pct(best["change_%"], signed=True),
              border=True)
    k2.metric("Worst today", short.get(worst["symbol"], worst["symbol"]), ui.fmt_pct(worst["change_%"], signed=True),
              border=True)
    k3.metric("Up / down", f"{up} ▲ / {down} ▼", f"{len(day) - up - down} unchanged", delta_color="off",
              delta_arrow="off", border=True)
    k4.metric("Trading day", f"{day_date:%a %d %b}", f"vs previous close", delta_color="off",
              delta_arrow="off", border=True)

    data = day.assign(direction=day["change_%"].ge(0).map({True: "Up", False: "Down"}),
                      label=day["symbol"].map(lambda s: short.get(s, s)))
    bars = alt.Chart(data, title=f"Day change — {day_date:%A %d %B %Y}").mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("label:N", sort=data["label"].tolist(), title=None),
        x=alt.X("change_%:Q", title="Change vs previous close (%)"),
        color=alt.Color("direction:N", title=None, scale=alt.Scale(domain=["Up", "Down"], range=[ui.GOOD, ui.CRITICAL])),
        tooltip=[alt.Tooltip("symbol:N", title="Symbol"), alt.Tooltip("name:N", title="Name"),
                 alt.Tooltip("prev_close:Q", title="Prev close", format=",.2f"),
                 alt.Tooltip("close:Q", title="Close", format=",.2f"),
                 alt.Tooltip("change_%:Q", title="Change", format="+.2f")],
    )
    text = bars.mark_text(align="left", dx=4, fontSize=11, color=ui.TEXT_2).encode(
        text=alt.Text("change_%:Q", format="+.2f"))
    ui.chart((bars + text).properties(height=max(200, 34 * len(data))))

    st.subheader("Today's numbers")
    st.dataframe(
        ui.color_returns(day.drop(columns=["date"]), ["change", "change_%"]),
        hide_index=True,
        width="stretch",
        column_config={
            "symbol": st.column_config.TextColumn("Symbol", pinned=True),
            "name": st.column_config.TextColumn("Name"),
            "category": st.column_config.TextColumn("Type"),
            "prev_close": st.column_config.NumberColumn("Prev close", format="%.2f"),
            "close": st.column_config.NumberColumn("Close", format="%.2f"),
            "change": st.column_config.NumberColumn("Change", format="%+.2f"),
            "change_%": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
            "high": st.column_config.NumberColumn("Day high", format="%.2f"),
            "low": st.column_config.NumberColumn("Day low", format="%.2f"),
            "range_%": st.column_config.NumberColumn("Day range", format="%.2f%%"),
            "volume": st.column_config.NumberColumn("Volume", format="localized"),
        },
    )


def body() -> None:
    catalog, names, labels = ui.catalog_maps()
    etf_list = catalog[catalog["is_etf"].fillna(False)]["symbol"].tolist()
    stock_list = catalog[~catalog["is_etf"].fillna(False)]["symbol"].tolist()
    controls(etf_list, stock_list, labels)

    etfs, stocks = st.session_state["sel_etfs"], st.session_state["sel_stocks"]
    small = st.session_state["sel_small_cap"]
    start, end = ui.window_dates()
    if start >= end:
        st.error("The start date must be before the end date.")
        return
    needed = list(dict.fromkeys(etfs + stocks + (ui.SMALL_CAP_BASKET if small else [])))
    if not needed:
        st.info("Choose at least one ETF or stock above, or turn on the small-cap index.")
        return

    with st.spinner(f"Loading {len(needed)} symbols…"):
        raw = ui.load_history(tuple(needed), start.isoformat(), end.isoformat(), ui.bust())
    missing = [s for s in etfs + stocks if s not in raw or len(raw[s]) < 2]
    if missing:
        st.warning(f"No trading data in this window for: {', '.join(missing)}")

    assets: dict[str, pd.DataFrame] = {}
    cats: dict[str, str] = {}
    for s in etfs:
        if s in raw and len(raw[s]) >= 2:
            assets[s], cats[s] = raw[s], ("Big-Cap ETF" if s == "UBLPETF" else "ETF")
    if small:
        basket = {s: raw[s] for s in ui.SMALL_CAP_BASKET if s in raw and len(raw[s]) >= 2}
        if basket:
            idx = build_equal_weight_index(basket)
            if len(idx) >= 2:
                assets["SMALL_CAP_IDX"], cats["SMALL_CAP_IDX"] = idx, "Small-Cap Index"
    for s in stocks:
        if s in raw and len(raw[s]) >= 2:
            assets[s], cats[s] = raw[s], "Company"
    if not assets:
        st.error("No trading data available for this selection and window.")
        return

    if st.session_state.get("window") == "1D":
        day_view(assets, cats, names)
        st.subheader("Deep dive")
        st.caption("Last two weeks, for context.")
        sym = st.selectbox("Asset", list(assets), format_func=lambda s: labels.get(s, s), key="dive_sym",
                           label_visibility="collapsed")
        df = assets[sym]
        deep_dive(sym, df, pd.Series(compute_metrics(df, sym, cats[sym])), labels.get(sym, sym))
        return

    summary = pd.DataFrame([compute_metrics(df, s, cats[s]) for s, df in assets.items()])
    summary.insert(1, "name", summary["symbol"].map(lambda s: names.get(s, s)))

    best = summary.loc[summary["annual_ret_%"].idxmax()]
    calm = summary.loc[summary["volatility_%"].idxmin()]
    bull = int((summary["ma_signal"] == "Bullish").sum())
    k1, k2, k3, k4 = st.columns(4)
    short = {"SMALL_CAP_IDX": "Small-cap idx"}
    k1.metric("Best performer", short.get(best["symbol"], best["symbol"]), ui.fmt_pct(best["total_ret_%"], signed=True) + " total", border=True)
    k2.metric("Least volatile", short.get(calm["symbol"], calm["symbol"]), f"{calm['volatility_%']:.1f}% volatility", delta_color="off", delta_arrow="off",
              border=True)
    k3.metric("In an uptrend", f"{bull} of {len(summary)}", "close > SMA 20 > SMA 50", delta_color="off", delta_arrow="off",
              border=True)
    k4.metric("Trading days", f"{int(summary['days'].max())}", f"{start:%d %b %y} → {end:%d %b %y}",
              delta_color="off", delta_arrow="off", border=True)

    funds = {s: d for s, d in assets.items() if cats[s] != "Company"}
    cos = {s: d for s, d in assets.items() if cats[s] == "Company"}
    if funds:
        c = growth_chart(funds, "ETFs and small-cap index — growth of 100", names)
        if c is not None:
            ui.chart(c)
    if cos:
        c = growth_chart(cos, "Stocks — growth of 100", names)
        if c is not None:
            ui.chart(c)

    st.subheader("Performance and risk")
    cols = [c for c in METRIC_COLUMNS if c in summary.columns]
    st.dataframe(ui.color_returns(summary[cols], ["total_ret_%", "annual_ret_%", "last_daily_ret_%"]),
                 hide_index=True, width="stretch", column_config=METRIC_COLUMNS)

    if {"Big-Cap ETF", "Small-Cap Index", "Company"} <= set(summary["category"]):
        with st.expander("Automated checks"):
            for note in run_checks(summary):
                st.markdown(f"- {note}")

    st.subheader("Deep dive")
    sym = st.selectbox("Asset", list(assets), format_func=lambda s: labels.get(s, s), key="dive_sym",
                       label_visibility="collapsed")
    deep_dive(sym, assets[sym], summary[summary["symbol"] == sym].iloc[0], labels.get(sym, sym))


ui.page_header(
    "Stocks & ETFs",
    "Compare growth, returns, volatility and trend for any PSX ETFs and stocks, plus an equal-weighted small-cap index.",
    eyebrow="Equities",
)
ui.run_live(body)

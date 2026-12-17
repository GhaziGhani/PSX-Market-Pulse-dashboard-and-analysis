"""Lightweight Streamlit localhost dashboard for PSX ETFs, indices, and stocks."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from analysis import (
    build_equal_weight_index,
    compare_horizons,
    compute_metrics,
    compute_series_analytics,
    fetch_many,
    get_top_performers,
    list_available_symbols,
    run_checks,
)

SMALL_CAP_BASKET = ["TSPL", "FPRM", "DEL", "786", "BFMOD"]
DEFAULT_ETFS = ["UBLPETF", "NITGETF", "MZNPETF", "MIIETF"]
DEFAULT_STOCKS = ["OGDC", "MEBL", "LUCK", "SYS"]

st.set_page_config(page_title="PSX Market Dashboard", layout="wide")


@st.cache_data(ttl=3600, show_spinner=False)
def load_catalog() -> pd.DataFrame:
    return list_available_symbols()


@st.cache_data(ttl=300, show_spinner=False)
def load_history(
    symbols: tuple[str, ...],
    start_str: str,
    end_str: str,
    use_cache: bool = True,
    _bust: int = 0,
) -> dict[str, pd.DataFrame]:
    return fetch_many(
        list(symbols),
        start=start_str,
        end=end_str,
        skip_errors=True,
        use_cache=use_cache,
    )


@st.cache_data(ttl=60, show_spinner=False)
def load_top_performers(
    period: str,
    start_str: str | None,
    end_str: str | None,
    universe_size: int,
    top_n: int,
    use_cache: bool,
    _bust: int = 0,
) -> pd.DataFrame:
    return get_top_performers(
        period=period,
        start=start_str,
        end=end_str,
        universe_size=universe_size,
        top_n=top_n,
        use_cache=use_cache,
    )


def slice_range(
    frames: dict[str, pd.DataFrame],
    start_dt: date,
    end_dt: date,
) -> dict[str, pd.DataFrame]:
    start_ts, end_ts = pd.Timestamp(start_dt), pd.Timestamp(end_dt)
    sliced: dict[str, pd.DataFrame] = {}
    for sym, df in frames.items():
        sub = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].reset_index(drop=True)
        if len(sub) >= 2:
            sliced[sym] = sub
    return sliced


def normalized_chart(
    frames: dict[str, pd.DataFrame],
    title: str,
    name_map: dict[str, str],
) -> alt.Chart:
    series = []
    for sym, df in frames.items():
        base = float(df["close"].iloc[0])
        if base <= 0:
            continue
        tmp = pd.DataFrame(
            {
                "date": df["date"],
                "symbol": sym,
                "name": name_map.get(sym, sym),
                "indexed_value": (df["close"] / base) * 100.0,
            }
        )
        series.append(tmp)
    plot_df = pd.concat(series, ignore_index=True)
    return (
        alt.Chart(plot_df, title=title)
        .mark_line()
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("indexed_value:Q", title="Indexed Value (Base = 100)"),
            color=alt.Color("symbol:N", title="Symbol"),
            tooltip=["date:T", "symbol:N", "name:N", alt.Tooltip("indexed_value:Q", format=".2f")],
        )
        .interactive()
    )


def main() -> None:
    st.title("PSX Market & Volatility Dashboard")
    st.caption(
        "Compare PSX ETFs, an equal-weighted Small-Cap Index, and individual PSX stocks "
        "across custom dates and 5Y / 10Y / 15Y horizons."
    )

    catalog = load_catalog()
    name_map = dict(zip(catalog["symbol"], catalog["name"]))
    name_map["SMALL_CAP_IDX"] = "Small-Cap Index (TSPL, FPRM, DEL, 786, BFMOD)"
    label_map = {sym: f"{sym} — {name}" for sym, name in name_map.items()}

    etf_list = catalog[catalog["is_etf"].fillna(False)]["symbol"].tolist()
    stock_list = catalog[~catalog["is_etf"].fillna(False)]["symbol"].tolist()

    # --- Sidebar Controls ---
    st.sidebar.header("Live Updates & API")
    if "refresh_bust" not in st.session_state:
        st.session_state["refresh_bust"] = 0

    live_mode = st.sidebar.toggle("Live Auto-Refresh", value=False)
    interval_label = st.sidebar.selectbox(
        "Refresh Interval",
        options=["30s", "60s", "5m"],
        index=1,
        disabled=not live_mode,
    )
    interval_secs = {"30s": 30, "60s": 60, "5m": 300}[interval_label]
    if st.sidebar.button("Refresh Now", width="stretch"):
        st.session_state["refresh_bust"] += 1
        st.cache_data.clear()

    st.sidebar.caption(
        f"Last rendered: **{datetime.now().strftime('%H:%M:%S')}** | "
        "REST API: `http://localhost:8000/docs`"
    )

    st.sidebar.header("Filters & Date Range")
    preset = st.sidebar.radio(
        "Time Window",
        options=["1Y", "5Y", "10Y", "15Y", "Custom"],
        index=0,
        horizontal=True,
    )

    today = date.today()
    preset_years = {"1Y": 1, "5Y": 5, "10Y": 10, "15Y": 15}
    if preset == "Custom":
        start_dt = st.sidebar.date_input("Start Date", value=today - timedelta(days=365))
        end_dt = st.sidebar.date_input("End Date", value=today)
    else:
        yrs = preset_years[preset]
        start_dt = date(today.year - yrs, today.month, min(today.day, 28))
        end_dt = today
        st.sidebar.caption(f"Selected window: **{start_dt}** to **{end_dt}**")

    if start_dt >= end_dt:
        st.error("Start Date must be earlier than End Date.")
        return

    selected_etfs = st.sidebar.multiselect(
        "PSX ETFs",
        options=etf_list,
        default=[s for s in DEFAULT_ETFS if s in etf_list],
        format_func=lambda s: label_map.get(s, s),
    )
    include_small_idx = st.sidebar.checkbox(
        "Include Small-Cap Index (5-stock basket)",
        value=True,
    )
    selected_stocks = st.sidebar.multiselect(
        "Individual PSX Stocks",
        options=stock_list,
        default=[s for s in DEFAULT_STOCKS if s in stock_list],
        format_func=lambda s: label_map.get(s, s),
    )

    # Fetch only the active window initially so first load & new stocks stay fast.
    needed_symbols = list(
        dict.fromkeys(
            selected_etfs
            + selected_stocks
            + (SMALL_CAP_BASKET if include_small_idx else [])
        )
    )
    if not needed_symbols:
        st.warning("Select at least one ETF, Small-Cap Index, or Stock from the sidebar.")
        return

    def build_assets(raw_frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        assets: dict[str, pd.DataFrame] = {}
        cats: dict[str, str] = {}
        for sym in selected_etfs:
            if sym in raw_frames:
                assets[sym] = raw_frames[sym]
                cats[sym] = "Big-Cap ETF" if sym == "UBLPETF" else "ETF"
        if include_small_idx:
            basket = {s: raw_frames[s] for s in SMALL_CAP_BASKET if s in raw_frames}
            if basket:
                assets["SMALL_CAP_IDX"] = build_equal_weight_index(basket)
                cats["SMALL_CAP_IDX"] = "Small-Cap Index"
        for sym in selected_stocks:
            if sym in raw_frames:
                assets[sym] = raw_frames[sym]
                cats[sym] = "Company"
        return assets, cats

    def render_body() -> None:
        bust = st.session_state["refresh_bust"]
        if live_mode:
            st.caption(f"Live mode active — auto-refreshing every {interval_label}. Last sync: {datetime.now().strftime('%H:%M:%S')}")

        with st.spinner(f"Loading PSX data for {len(needed_symbols)} symbols..."):
            raw_window = load_history(
                tuple(needed_symbols),
                start_dt.isoformat(),
                end_dt.isoformat(),
                use_cache=True,
                _bust=bust,
            )

        missing = [s for s in needed_symbols if s not in raw_window]
        if missing:
            st.sidebar.warning(f"No data returned for: {', '.join(missing)}")

        raw_assets, categories = build_assets(raw_window)
        window_assets = slice_range(raw_assets, start_dt, end_dt)
        if not window_assets:
            st.error("No trading data available in the selected date range.")
            return

        summary_rows = [
            compute_metrics(df, sym, categories[sym]) for sym, df in window_assets.items()
        ]
        summary_df = pd.DataFrame(summary_rows)
        summary_df.insert(1, "name", summary_df["symbol"].map(lambda s: name_map.get(s, s)))

        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "ETFs & Index Performance",
                "Stocks & Volatility Analysis",
                "5Y / 10Y / 15Y Comparison",
                "Best Performing Stocks",
                "Available Stocks & ETFs",
            ]
        )

        # --- Tab 1: ETFs & Index Performance ---
        with tab1:
            etf_idx_frames = {
                s: df for s, df in window_assets.items() if categories[s] != "Company"
            }
            etf_idx_summary = summary_df[summary_df["category"] != "Company"]

            if etf_idx_summary.empty:
                st.info("Enable at least one ETF or the Small-Cap Index in the sidebar.")
            else:
                c1, c2, c3 = st.columns(3)
                best_etf = etf_idx_summary.loc[etf_idx_summary["annual_ret_%"].idxmax()]
                low_vol = etf_idx_summary.loc[etf_idx_summary["volatility_%"].idxmin()]
                c1.metric("Top Annualized Return", best_etf["symbol"], f"{best_etf['annual_ret_%']}%")
                c1.caption(best_etf["name"])
                c2.metric("Lowest Volatility", low_vol["symbol"], f"{low_vol['volatility_%']}%")
                c2.caption(low_vol["name"])
                c3.metric("Assets Compared", len(etf_idx_summary), f"{preset} window")

                st.altair_chart(
                    normalized_chart(
                        etf_idx_frames,
                        "ETF & Small-Cap Index Growth (Base = 100)",
                        name_map,
                    ),
                    width="stretch",
                )
                st.subheader("ETF & Index Metrics")
                st.dataframe(etf_idx_summary, width="stretch", hide_index=True)

                if (
                    "Big-Cap ETF" in summary_df["category"].values
                    and "Small-Cap Index" in summary_df["category"].values
                    and not summary_df[summary_df["category"] == "Company"].empty
                ):
                    st.subheader("Automated Checks")
                    for note in run_checks(summary_df):
                        st.write(f"- {note}")

        # --- Tab 2: Individual Stocks & Historical Volatility Analysis ---
        with tab2:
            st.subheader("Summary Table (Returns, Volatility, High-Low & Moving Averages)")
            st.dataframe(summary_df, width="stretch", hide_index=True)

            inspect_sym = st.selectbox(
                "Inspect Historical Price, High-Low & Volatility for:",
                options=list(window_assets.keys()),
                format_func=lambda s: label_map.get(s, s),
            )
            inspect_label = label_map.get(inspect_sym, inspect_sym)
            analytics = compute_series_analytics(window_assets[inspect_sym])

            m1, m2, m3, m4 = st.columns(4)
            row = summary_df[summary_df["symbol"] == inspect_sym].iloc[0]
            m1.metric("Latest Close", f"{row['close']}", f"{row['last_daily_ret_%']}% daily")
            m2.metric("Annualized Return", f"{row['annual_ret_%']}%", f"{row['total_ret_%']}% total")
            m3.metric(
                "Volatility / Std Dev",
                f"{row['volatility_%']}% ann.",
                f"Daily Std: {row['daily_std_%']}% | Price Std: {row['price_std']}",
            )
            m4.metric("Period High / Low", f"{row['period_high']} / {row['period_low']}", row["ma_signal"])

            price_melt = analytics[["date", "close", "sma_20", "sma_50"]].melt(
                "date", var_name="series", value_name="price"
            )
            price_chart = (
                alt.Chart(price_melt, title=f"{inspect_label} — Close & Moving Averages (SMA 20 / SMA 50)")
                .mark_line()
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("price:Q", title="Price", scale=alt.Scale(zero=False)),
                    color=alt.Color("series:N", title="Series"),
                    tooltip=["date:T", "series:N", alt.Tooltip("price:Q", format=".2f")],
                )
                .interactive()
            )
            st.altair_chart(price_chart, width="stretch")

            col_a, col_b = st.columns(2)
            with col_a:
                vol_metric = st.radio(
                    "Volatility Chart Measure",
                    options=["rolling_vol_20_%", "rolling_std_20_%"],
                    format_func=lambda c: "Annualized Volatility (%)" if c == "rolling_vol_20_%" else "Daily Return Std Dev (%)",
                    horizontal=True,
                )
                vol_title = (
                    "20-Day Rolling Annualized Volatility (%)"
                    if vol_metric == "rolling_vol_20_%"
                    else "20-Day Rolling Daily Return Std Dev (%)"
                )
                vol_chart = (
                    alt.Chart(analytics.dropna(subset=[vol_metric]), title=vol_title)
                    .mark_line(color="#e45756")
                    .encode(
                        x=alt.X("date:T", title="Date"),
                        y=alt.Y(f"{vol_metric}:Q", title="Std / Volatility (%)"),
                        tooltip=["date:T", alt.Tooltip(f"{vol_metric}:Q", format=".3f")],
                    )
                    .interactive()
                )
                st.altair_chart(vol_chart, width="stretch")

            with col_b:
                hl_chart = (
                    alt.Chart(analytics, title="Daily High-Low Spread (%)")
                    .mark_area(opacity=0.45, line=True, color="#4c78a8")
                    .encode(
                        x=alt.X("date:T", title="Date"),
                        y=alt.Y("hl_spread_%:Q", title="High-Low Spread (%)"),
                        tooltip=["date:T", alt.Tooltip("hl_spread_%:Q", format=".2f")],
                    )
                    .interactive()
                )
                st.altair_chart(hl_chart, width="stretch")

            ret_chart = (
                alt.Chart(analytics.dropna(subset=["daily_ret_%"]), title=f"{inspect_label} — Daily Returns (%)")
                .mark_bar()
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("daily_ret_%:Q", title="Daily Return (%)"),
                    color=alt.condition(
                        alt.datum["daily_ret_%"] >= 0,
                        alt.value("#2ca02c"),
                        alt.value("#d62728"),
                    ),
                    tooltip=["date:T", alt.Tooltip("daily_ret_%:Q", format=".2f")],
                )
                .interactive()
            )
            st.altair_chart(ret_chart, width="stretch")

        # --- Tab 3: 5Y / 10Y / 15Y Comparison ---
        with tab3:
            st.info(
                "PSX's EOD feed typically retains up to ~10 years of daily history (from Dec 2016 onward), "
                "and newer ETFs start from their listing date. The table shows exact `actual_start` and `years_available`."
            )
            wide_start = date(end_dt.year - 15, end_dt.month, min(end_dt.day, 28))
            already_wide = start_dt <= wide_start
            if "load_15y" not in st.session_state:
                st.session_state["load_15y"] = False

            if not already_wide and not st.session_state["load_15y"]:
                st.info("15-year history is loaded on demand so the main dashboard opens quickly.")
                if st.button("Load 5Y / 10Y / 15Y Comparison", key="btn_load_15y"):
                    st.session_state["load_15y"] = True
                    st.rerun()
                horizon_df = pd.DataFrame()
            else:
                if already_wide:
                    horizon_assets = raw_assets
                else:
                    with st.spinner("Loading up to 15 years of PSX history..."):
                        raw_15y = load_history(
                            tuple(needed_symbols),
                            wide_start.isoformat(),
                            end_dt.isoformat(),
                            use_cache=True,
                            _bust=bust,
                        )
                    horizon_assets, _ = build_assets(raw_15y)
                horizon_df = compare_horizons(
                    horizon_assets, horizons=(5, 10, 15), end_date=pd.Timestamp(end_dt)
                )

            if not horizon_df.empty:
                horizon_df.insert(1, "name", horizon_df["symbol"].map(lambda s: name_map.get(s, s)))
                metric_choice = st.radio(
                    "Compare Metric Across Horizons",
                    options=["annual_ret_%", "total_ret_%", "volatility_%", "daily_std_%"],
                    horizontal=True,
                )
                bar = (
                    alt.Chart(horizon_df, title=f"5Y / 10Y / 15Y Comparison ({metric_choice})")
                    .mark_bar()
                    .encode(
                        x=alt.X("symbol:N", title="Symbol"),
                        xOffset="horizon:N",
                        y=alt.Y(f"{metric_choice}:Q", title=metric_choice),
                        color=alt.Color("horizon:N", sort=["5Y", "10Y", "15Y"], title="Horizon"),
                        tooltip=[
                            "symbol:N",
                            "name:N",
                            "horizon:N",
                            "actual_start:N",
                            "years_available:Q",
                            "total_ret_%:Q",
                            "annual_ret_%:Q",
                            "volatility_%:Q",
                        ],
                    )
                )
                st.altair_chart(bar, width="stretch")
                st.dataframe(horizon_df, width="stretch", hide_index=True)

        # --- Tab 4: Best Performing Stocks ---
        with tab4:
            st.subheader("Best Performing PSX Stocks")
            p_col1, p_col2, p_col3 = st.columns([2, 1, 1])
            perf_period_label = p_col1.radio(
                "Ranking Period",
                options=["Day (Live ALLSHR)", "Month (30D)", "Year (1Y)", "Custom"],
                horizontal=True,
            )
            period_map = {
                "Day (Live ALLSHR)": "day",
                "Month (30D)": "month",
                "Year (1Y)": "year",
                "Custom": "custom",
            }
            perf_period = period_map[perf_period_label]
            top_n = p_col2.slider("Top N Stocks", min_value=5, max_value=30, value=15, step=5)
            universe_size = p_col3.selectbox(
                "KSE-100 Universe",
                options=[15, 30, 50, 100],
                index=1,
                disabled=(perf_period == "day"),
                help="Top N KSE-100 companies by market cap evaluated for Month / Year / Custom.",
            )

            custom_start_str: str | None = None
            custom_end_str: str | None = None
            if perf_period == "custom":
                dc1, dc2 = st.columns(2)
                c_start = dc1.date_input("Custom Start", value=today - timedelta(days=90), key="perf_start")
                c_end = dc2.date_input("Custom End", value=today, key="perf_end")
                custom_start_str, custom_end_str = c_start.isoformat(), c_end.isoformat()

            with st.spinner("Ranking top performing PSX stocks..."):
                top_df = load_top_performers(
                    period=perf_period,
                    start_str=custom_start_str,
                    end_str=custom_end_str,
                    universe_size=universe_size,
                    top_n=top_n,
                    use_cache=not live_mode,
                    _bust=bust,
                )

            if top_df.empty:
                st.warning("No performance data returned for the selected period.")
            else:
                ret_col = "change_pct" if perf_period == "day" else "total_ret_%"
                top_chart = (
                    alt.Chart(top_df, title=f"Top {len(top_df)} Performing Stocks ({perf_period_label})")
                    .mark_bar(color="#2ca02c")
                    .encode(
                        x=alt.X(f"{ret_col}:Q", title="Return (%)"),
                        y=alt.Y("symbol:N", sort="-x", title="Symbol"),
                        tooltip=[c for c in ("symbol", "name", ret_col, "current", "close", "volatility_%", "volume") if c in top_df.columns],
                    )
                )
                st.altair_chart(top_chart, width="stretch")
                st.dataframe(top_df, width="stretch", hide_index=True)

        # --- Tab 5: Available Stocks & ETFs ---
        with tab5:
            st.subheader("All Available PSX Stocks & ETFs")
            f1, f2 = st.columns([2, 1])
            query = f1.text_input("Search by symbol, company name, or sector", "")
            kind = f2.selectbox("Filter Type", ["All", "ETFs Only", "Stocks Only", "GEM Board"])

            filtered = catalog.copy()
            if kind == "ETFs Only":
                filtered = filtered[filtered["is_etf"].fillna(False)]
            elif kind == "Stocks Only":
                filtered = filtered[~filtered["is_etf"].fillna(False)]
            elif kind == "GEM Board":
                filtered = filtered[filtered["is_gem"].fillna(False)]

            if query.strip():
                q = query.strip().lower()
                mask = (
                    filtered["symbol"].str.lower().str.contains(q, na=False)
                    | filtered["name"].str.lower().str.contains(q, na=False)
                    | filtered["sector_name"].str.lower().str.contains(q, na=False)
                )
                filtered = filtered[mask]

            st.caption(f"Showing {len(filtered)} of {len(catalog)} symbols.")
            st.dataframe(filtered, width="stretch", hide_index=True)

    if live_mode:
        st.fragment(run_every=interval_secs)(render_body)()
    else:
        render_body()


if __name__ == "__main__":
    main()

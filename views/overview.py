"""Overview: today's market at a glance plus headline interest rates."""

from __future__ import annotations

from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

import ui
from fixed_income import rate_snapshot


def _index_trend(days: int = 365) -> pd.DataFrame | None:
    end = date.today()
    return ui.load_one("KSE100", (end - timedelta(days=days)).isoformat(), end.isoformat(), ui.bust())


def _movers_table(df: pd.DataFrame, title: str) -> None:
    st.markdown(f"**{title}**")
    st.dataframe(
        ui.color_returns(df[["symbol", "name", "current", "change_pct"]], ["change_pct"]),
        hide_index=True,
        width="stretch",
        column_config={
            "symbol": st.column_config.TextColumn("Symbol", width="small"),
            "name": st.column_config.TextColumn("Company"),
            "current": st.column_config.NumberColumn("Price", format="%.2f"),
            "change_pct": st.column_config.NumberColumn("Change", format="%+.2f%%"),
        },
    )


def body() -> None:
    live = ui.live_mode()
    try:
        allshr = ui.load_live_index("ALLSHR", live, ui.bust())
        kse = ui.load_live_index("KSE100", live, ui.bust())
    except Exception as exc:
        st.error(f"Couldn't reach PSX for the live market snapshot: {exc}")
        return

    trend = _index_trend()
    traded = allshr[allshr["volume"].fillna(0) > 0]
    up, down = int((traded["change"] > 0).sum()), int((traded["change"] < 0).sum())
    flat = int(len(traded) - up - down)
    kse_pts = float(kse["idx_point"].sum()) if "idx_point" in kse else None

    c1, c2, c3, c4 = st.columns(4)
    if trend is not None and len(trend) >= 2:
        last, prev = trend["close"].iloc[-1], trend["close"].iloc[-2]
        c1.metric(
            "KSE-100 (last close)",
            ui.fmt_num(last, 0),
            f"{(last / prev - 1) * 100:+.2f}% on the day",
            border=True,
        )
    else:
        c1.metric("KSE-100 points today", ui.fmt_num(kse_pts, 0), border=True)
    c2.metric(
        "KSE-100 move today",
        f"{kse_pts:+,.0f} pts" if kse_pts is not None else "—",
        "live, in index points",
        delta_color="off", delta_arrow="off",
        border=True,
    )
    c3.metric(
        "Advancers / decliners",
        f"{up} ▲ / {down} ▼",
        f"{flat} unchanged · {len(traded)} traded",
        delta_color="off", delta_arrow="off",
        border=True,
    )
    c4.metric("All-Share volume", f"{traded['volume'].sum() / 1e6:,.0f}M shares", border=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        if trend is not None and len(trend) >= 2:
            base = alt.Chart(trend, title="KSE-100 index — last 12 months")
            y_scale = alt.Scale(domain=[float(trend["close"].min()) * 0.97, float(trend["close"].max()) * 1.01],
                                nice=False)
            line = base.mark_area(clip=True,
                line={"color": ui.SERIES[0], "strokeWidth": 2},
                color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0,
                                   stops=[alt.GradientStop(color="#ffffff", offset=0),
                                          alt.GradientStop(color="#84b9f3", offset=1)]),
                opacity=0.55,
            ).encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("close:Q", title="Index level", axis=alt.Axis(format=",.0f"),
                        scale=y_scale),
            )
            hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
            pts = base.mark_point(color=ui.SERIES[0], size=70).encode(
                x="date:T", y=alt.Y("close:Q", scale=y_scale),
                opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("close:Q", title="Close", format=",.2f")],
            ).add_params(hover)
            rule = base.mark_rule(color="#b5bac1").encode(x="date:T").transform_filter(hover)
            ui.chart((line + rule + pts).properties(height=320))
        else:
            st.info("KSE-100 history is unavailable right now.")

    with right:
        try:
            bonds = ui.load_bonds(ui.bust())
            snap = rate_snapshot(bonds)
        except Exception:
            snap = None
        st.markdown("**Interest rates** <span class='note'>· from PSX-listed government debt</span>",
                    unsafe_allow_html=True)
        if snap:
            r1, r2 = st.columns(2)
            r1.metric("Floating PIB rate", ui.fmt_pct(snap["floating_pib_rate"]),
                      f"reset {pd.Timestamp(snap['latest_reset_date']):%d %b}" if snap["latest_reset_date"] else None, delta_color="off", delta_arrow="off", border=True)
            curve = {c["tenor_years"]: c for c in snap["curve"]}
            ten = curve.get(10.0) or (snap["curve"][-1] if snap["curve"] else None)
            r2.metric(
                f"{int(ten['tenor_years'])}-year PIB" if ten else "Long-term PIB",
                ui.fmt_pct(ten["coupon_rate"]) if ten else "—",
                f"issued {pd.Timestamp(ten['issue_date']):%b %Y}" if ten else None,
                delta_color="off", delta_arrow="off",
                border=True,
            )
            r3, r4 = st.columns(2)
            r3.metric("Corporate coupon", ui.fmt_pct(snap["corporate_avg_coupon"]), border=True)
            r4.metric("Corporate spread", ui.fmt_pct(snap["corporate_spread_vs_floating_pib"], signed=True),
                      "over floating PIB", delta_color="off", delta_arrow="off", border=True)
            st.page_link("views/rates.py", label="Explore interest rates", icon=":material/percent:")
        else:
            st.info("Bond data is unavailable right now.")

    st.subheader("Today's biggest movers")
    st.caption("All-Share index constituents that traded today.")
    movers = traded.dropna(subset=["change_pct"]).sort_values("change_pct", ascending=False)
    g, l = st.columns(2, gap="large")
    with g:
        _movers_table(movers.head(8), "Top gainers")
    with l:
        _movers_table(movers.tail(8).iloc[::-1], "Top losers")


def render() -> None:
    ui.page_header(
        "Market overview",
        "Pakistan Stock Exchange today: index level, breadth, the biggest movers and where interest rates stand.",
        eyebrow="PSX Market Pulse",
    )
    ui.run_live(body)


render()

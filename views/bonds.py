"""Bonds: every PSX-listed debt security - PIBs, T-bills, GoP Sukuk and corporate TFCs/sukuk."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import ui
from fixed_income import SEGMENT_ORDER, filter_bonds, upcoming_coupons

ui.page_header(
    "Bonds",
    "Government and corporate debt listed on PSX: what's outstanding, when it matures and what it pays.",
    eyebrow="Fixed income",
)

try:
    bonds = ui.load_bonds(ui.bust())
except Exception as exc:
    st.error(f"Couldn't load PSX bond listings: {exc}")
    st.stop()

RATE_GROUP = {
    "PIB (Fixed)": "Government · fixed rate",
    "Sukuk (Fixed Rate)": "Government · fixed rate",
    "PIB (Floating)": "Government · floating rate",
    "Sukuk (Variable Rate)": "Government · floating rate",
    "Corporate Sukuk": "Corporate",
    "TFC / Corporate Bond": "Corporate",
}
GROUPS = ["Government · fixed rate", "Government · floating rate", "Corporate"]

with st.container(border=True):
    a, b, c, d = st.columns([1.3, 1.6, 1.4, 0.8], vertical_alignment="bottom")
    segment = a.selectbox("Market", ["All markets", *SEGMENT_ORDER], key="bd_segment")
    seg = None if segment == "All markets" else segment
    pool = bonds if seg is None else bonds[bonds["segment"] == seg]
    kinds = b.multiselect("Instrument", sorted(pool["instrument"].unique()), key="bd_kinds",
                          placeholder="All instruments")
    query = c.text_input("Search", key="bd_q", placeholder="Name or code, e.g. 10 Year, HBL")
    matured = d.toggle("Show matured", key="bd_matured")

view = filter_bonds(bonds, segment=seg, query=query, include_matured=matured)
if kinds:
    view = view[view["instrument"].isin(kinds)]

live = view[~view["is_matured"]]
coupons = live["coupon_rate"].dropna()
due = upcoming_coupons(view)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Securities shown", f"{len(view):,}", f"{int(live['is_government'].sum())} government · "
          f"{int((~live['is_government']).sum())} corporate", delta_color="off", delta_arrow="off", border=True)
k2.metric("Average coupon", ui.fmt_pct(coupons.mean() if not coupons.empty else None),
          f"coupon-paying issues: {len(coupons)}", delta_color="off", delta_arrow="off", border=True)
k3.metric("Average time to maturity", f"{live['remaining_years'].mean():.1f} yrs" if not live.empty else "—",
          border=True)
k4.metric("Coupons due in 30 days", f"{len(due)}", border=True)

if view.empty:
    st.info("No securities match these filters.")
    st.stop()

left, right = st.columns(2, gap="large")
with left:
    prof = live.assign(year=live["maturity_date"].dt.year)
    prof = prof[prof["year"] <= pd.Timestamp.today().year + 30]
    prof = prof.groupby(["year", "segment"], as_index=False).size()
    segs = [s for s in SEGMENT_ORDER if s in set(prof["segment"])]
    ui.chart(
        alt.Chart(prof, title="Maturity profile — number of issues maturing each year")
        .mark_bar(stroke=ui.SURFACE, strokeWidth=2, cornerRadiusEnd=0)
        .encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("size:Q", title="Issues"),
            color=alt.Color("segment:N", title=None, scale=ui.color_scale(segs), sort=segs,
                            legend=alt.Legend(columns=2, labelLimit=260)),
            order=alt.Order("segment:N"),
            tooltip=[alt.Tooltip("year:O", title="Maturity year"), alt.Tooltip("segment:N", title="Market"),
                     alt.Tooltip("size:Q", title="Issues")],
        )
        .properties(height=320)
    )
with right:
    pts = live[~live["details_incomplete"]].dropna(subset=["coupon_rate"]).assign(group=lambda d: d["instrument"].map(RATE_GROUP)).dropna(
        subset=["group"])
    groups = [g for g in GROUPS if g in set(pts["group"])]
    if pts.empty:
        st.info("No coupon-paying securities in this selection (T-bills and discounted sukuk pay no coupon).")
    else:
        ui.chart(
            alt.Chart(pts, title="Coupon vs. time to maturity")
            .mark_point(filled=True, size=80, stroke=ui.SURFACE, strokeWidth=1.5, opacity=0.9)
            .encode(
                x=alt.X("remaining_years:Q", title="Years to maturity"),
                y=alt.Y("coupon_rate:Q", title="Coupon (%)", scale=alt.Scale(zero=False)),
                color=alt.Color("group:N", title=None, scale=ui.color_scale(groups), sort=groups),
                tooltip=[alt.Tooltip("security_name:N", title="Security"),
                         alt.Tooltip("instrument:N", title="Type"),
                         alt.Tooltip("coupon_rate:Q", title="Coupon", format=".2f"),
                         alt.Tooltip("maturity_date:T", title="Matures"),
                         alt.Tooltip("remaining_years:Q", title="Years left", format=".1f")],
            )
            .properties(height=320)
        )

st.subheader("Securities")
cols = ["security_name", "security_code", "instrument", "segment", "coupon_rate", "tenor_years",
        "issue_date", "maturity_date", "remaining_years", "next_coupon_date", "face_value"]
if matured:
    cols.append("is_matured")
table = view[cols].assign(
    coupon_rate=view["coupon_rate"].map(lambda v: "Discount" if pd.isna(v) else f"{v:.2f}%"),
)
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    height=460,
    column_config={
        "security_name": st.column_config.TextColumn("Security", width="large", pinned=True),
        "security_code": st.column_config.TextColumn("Code"),
        "instrument": st.column_config.TextColumn("Type"),
        "segment": st.column_config.TextColumn("Market"),
        "coupon_rate": st.column_config.TextColumn(
            "Coupon", help="'Discount' = sold below face value with no coupon (T-bills, discounted and zero-coupon issues)"),
        "tenor_years": st.column_config.NumberColumn("Tenor (yrs)", format="%g", help="Original term"),
        "issue_date": st.column_config.DateColumn("Issued", format="DD MMM YYYY"),
        "maturity_date": st.column_config.DateColumn("Matures", format="DD MMM YYYY"),
        "remaining_years": st.column_config.NumberColumn("Years left", format="%.1f"),
        "next_coupon_date": st.column_config.DateColumn("Next coupon", format="DD MMM YYYY"),
        "face_value": st.column_config.NumberColumn("Face value", format="localized"),
        "is_matured": st.column_config.CheckboxColumn("Matured"),
    },
)

if not due.empty:
    with st.expander(f"Coupon payments due in the next 30 days ({len(due)})"):
        st.dataframe(
            due[["next_coupon_date", "security_name", "instrument", "coupon_rate"]],
            hide_index=True,
            width="stretch",
            column_config={
                "next_coupon_date": st.column_config.DateColumn("Date", format="ddd DD MMM"),
                "security_name": st.column_config.TextColumn("Security"),
                "instrument": st.column_config.TextColumn("Type"),
                "coupon_rate": st.column_config.NumberColumn("Coupon", format="%.2f%%"),
            },
        )

st.caption("Source: PSX Fixed Income Securities Detail. These are listing details (coupon, dates), "
           "not traded prices or yields.")

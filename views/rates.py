"""Interest rates implied by PSX-listed government debt."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import ui
from fixed_income import CURVE_TENORS, floater_resets, latest_curve, new_issue_coupons, rate_snapshot

ui.page_header(
    "Interest rates",
    "Where Pakistan's interest rates stand, read from the coupons of government bonds listed on PSX.",
    eyebrow="Fixed income",
)

try:
    bonds = ui.load_bonds(ui.bust())
except Exception as exc:
    st.error(f"Couldn't load PSX bond listings: {exc}")
    st.stop()

snap = rate_snapshot(bonds)
curve = latest_curve(bonds)
by_tenor = {float(r.tenor_years): r for r in curve.itertuples()}

k = st.columns(5)
k[0].metric("Floating PIB rate", ui.fmt_pct(snap["floating_pib_rate"]),
            f"median of {snap['floating_pib_resets_used']} recent resets", delta_color="off", delta_arrow="off", border=True,
            help="Floating-rate PIB coupons reset every 6 months to the 6-month T-bill benchmark plus a small "
                 "spread, so recent resets track the short-term market rate.")
for col, tenor in zip(k[1:4], (3.0, 5.0, 10.0)):
    r = by_tenor.get(tenor)
    col.metric(f"{int(tenor)}-year PIB coupon", ui.fmt_pct(r.coupon_rate) if r else "—",
               f"issued {r.issue_date:%d %b %Y}" if r else "no recent issue", delta_color="off", delta_arrow="off", border=True)
k[4].metric("Corporate spread", ui.fmt_pct(snap["corporate_spread_vs_floating_pib"], signed=True),
            f"avg corporate coupon {ui.fmt_pct(snap['corporate_avg_coupon'])}", delta_color="off", delta_arrow="off", border=True)

left, right = st.columns(2, gap="large")
with left:
    if curve.empty:
        st.info("No fixed-rate PIB issued in the last two years.")
    else:
        cdata = curve.assign(label=curve["coupon_rate"].map(lambda v: f"{v:.2f}%"),
                             tenor=curve["tenor_years"].map(lambda t: f"{int(t)}Y"))
        base = alt.Chart(cdata, title="New-issue yield curve — latest fixed-rate PIB per tenor")
        enc = dict(x=alt.X("tenor_years:Q", title="Tenor (years)", scale=alt.Scale(domain=[0, max(11, cdata["tenor_years"].max() + 1)])),
                   y=alt.Y("coupon_rate:Q", title="Coupon (%)", scale=alt.Scale(zero=False, padding=20)))
        line = base.mark_line(color=ui.SERIES[0]).encode(**enc)
        dots = base.mark_point(color=ui.SERIES[0], size=90, stroke=ui.SURFACE, strokeWidth=2).encode(
            **enc,
            tooltip=[alt.Tooltip("tenor:N", title="Tenor"), alt.Tooltip("coupon_rate:Q", title="Coupon", format=".2f"),
                     alt.Tooltip("issue_date:T", title="Issued"), alt.Tooltip("security_name:N", title="Security")])
        text = base.mark_text(dx=-8, dy=-12, align="right", fontSize=11, color=ui.TEXT).encode(**enc, text="label:N")
        ui.chart((line + dots + text).properties(height=320))

with right:
    resets = floater_resets(bonds)
    if resets.empty:
        st.info("No floating-rate PIB resets in the last six months.")
    else:
        med = pd.DataFrame({"median": [float(resets["coupon_rate"].median())],
                            "date": [resets["prev_coupon_date"].max()]})
        med["label"] = med["median"].map(lambda v: f"6-month median {v:.2f}%")
        base = alt.Chart(resets, title="Floating-rate PIB coupon resets — last 6 months")
        dots = base.mark_point(color=ui.SERIES[0], size=80, stroke=ui.SURFACE, strokeWidth=1.5, opacity=0.9).encode(
            x=alt.X("prev_coupon_date:T", title="Reset date"),
            y=alt.Y("coupon_rate:Q", title="New coupon (%)", scale=alt.Scale(zero=False, padding=20)),
            tooltip=[alt.Tooltip("security_name:N", title="Security"),
                     alt.Tooltip("prev_coupon_date:T", title="Reset on"),
                     alt.Tooltip("coupon_rate:Q", title="Coupon", format=".2f"),
                     alt.Tooltip("next_coupon_date:T", title="Next reset")])
        rule = alt.Chart(med).mark_rule(color=ui.TEXT_2, strokeDash=[4, 3]).encode(y="median:Q")
        lbl = alt.Chart(med).mark_text(align="right", dy=-9, fontSize=11, color=ui.TEXT_2).encode(
            x="date:T", y="median:Q", text="label:N")
        ui.chart((dots + rule + lbl).properties(height=320))

st.subheader("The rate cycle")
st.caption("Coupon of each fixed-rate PIB when it was issued — a fixed coupon is set close to the market yield "
           "on the day of sale, so these points trace how rates have moved over the years.")
issues = new_issue_coupons(bonds)
issues = issues[issues["instrument"] == "PIB (Fixed)"]
main = [t for t in (3.0, 5.0, 10.0) if t in set(issues["tenor_years"])]
hist = issues[issues["tenor_years"].isin(main)].assign(tenor=lambda d: d["tenor_years"].map(lambda t: f"{int(t)}-year"))
if hist.empty:
    st.info("Not enough fixed-rate PIB history.")
else:
    domain = [f"{int(t)}-year" for t in main]
    base = alt.Chart(hist)
    enc = dict(x=alt.X("issue_date:T", title="Issue date"),
               y=alt.Y("coupon_rate:Q", title="Coupon at issue (%)", scale=alt.Scale(zero=False)),
               color=alt.Color("tenor:N", title=None, scale=ui.color_scale(domain), sort=domain))
    line = base.mark_line(strokeWidth=2, opacity=0.6).encode(**enc)
    dots = base.mark_point(size=70, stroke=ui.SURFACE, strokeWidth=1.5).encode(
        **enc,
        tooltip=[alt.Tooltip("security_name:N", title="Security"), alt.Tooltip("tenor:N", title="Tenor"),
                 alt.Tooltip("issue_date:T", title="Issued"),
                 alt.Tooltip("coupon_rate:Q", title="Coupon", format=".2f")])
    ui.chart((line + dots).properties(height=340))

with st.expander("How these rates are worked out"):
    st.markdown(
        f"""
- **Source:** the PSX *Fixed Income Securities Detail* listing (refreshed with the market). It gives each
  bond's coupon, tenor and coupon dates — not traded prices, so these are **coupon rates, not market yields**.
- **Floating PIB rate:** median new coupon of floating-rate PIBs reset in the last 45 days. Each reset is the
  6-month T-bill benchmark plus that bond's small fixed spread, so it closely tracks short-term rates.
- **Yield curve:** the coupon of the most recent fixed-rate PIB for each tenor ({", ".join(f"{t}Y" for t in CURVE_TENORS)}),
  shown only if issued in the last two years.
- **Corporate spread:** average coupon of outstanding corporate TFCs/sukuk minus the floating PIB rate.
- **Not included:** the SBP policy rate and KIBOR. The State Bank's website doesn't allow automated access,
  so they can't be fetched reliably.
"""
    )

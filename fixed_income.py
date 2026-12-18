"""PSX fixed income: listed bonds (PIBs, T-bills, GoP Sukuk, TFCs) and the interest
rates they imply.

Source: PSX "Fixed Income Securities Detail" page (``psxdata.debt_market()``).
These are listing records - coupon, tenor, issue and maturity dates and coupon
reset dates - not traded prices, so the rates here are *coupon* rates:

* Floating-rate PIBs reset their coupon every 6 months to the latest T-bill
  benchmark (plus a small issue spread), so their latest resets track the
  short-term market rate.
* A fixed-rate PIB's coupon is set close to the market yield on its issue date,
  so new-issue coupons by tenor trace the yield curve and the rate cycle.
"""

from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd
import psxdata

from analysis import _read_cache, _write_cache, is_cache_fresh

# PSX page tab order: GoP Sukuk, Public Debt, Privately Placed Debt, Government Debt.
SEGMENTS = {
    "table_0": "GoP Sukuk",
    "table_1": "Listed Corporate Debt",
    "table_2": "Privately Placed Corporate Debt",
    "table_3": "Government Securities",
}
SEGMENT_ORDER = list(SEGMENTS.values())
GOVERNMENT_SEGMENTS = {"GoP Sukuk", "Government Securities"}
DISCOUNT_TYPES = {"T-Bill", "Sukuk (Discounted)", "PIB (Zero Coupon)", "Sukuk (Zero Coupon)"}
CURVE_TENORS = (2, 3, 5, 10, 15, 20)

COLUMNS = [
    "security_code",
    "security_name",
    "segment",
    "instrument",
    "is_government",
    "tenor_years",
    "coupon_rate",
    "face_value",
    "issue_date",
    "maturity_date",
    "prev_coupon_date",
    "next_coupon_date",
    "remaining_years",
    "is_matured",
    "details_incomplete",
]

_TENOR_RE = re.compile(r"(\d+)\s*-?\s*(years?|yrs?|months?)\b", re.IGNORECASE)


def _tenor_years(name: str, code: str, issue: pd.Timestamp, maturity: pd.Timestamp) -> float:
    m = _TENOR_RE.search(name or "")
    if m:
        n = int(m.group(1))
        return round(n / 12.0, 2) if m.group(2).lower().startswith("month") else float(n)
    m = re.match(r"^P(\d{2})[A-Z]", code or "")
    if m:
        return float(int(m.group(1)))
    if pd.notna(issue) and pd.notna(maturity):
        return round((maturity - issue).days / 365.25, 1)
    return float("nan")


def classify_instrument(name: str, code: str, segment: str) -> str:
    n = (name or "").lower()
    c = (code or "").upper()
    if "treasu" in n or "t-bill" in n or re.match(r"^PK\d{2}TB", c):
        return "T-Bill"
    if segment == "GoP Sukuk":
        if "zero" in n:
            return "Sukuk (Zero Coupon)"
        if re.search(r"variable|\bvrr\b", n):
            return "Sukuk (Variable Rate)"
        if re.search(r"\bdis\b|discount", n):
            return "Sukuk (Discounted)"
        if re.search(r"fixed|\bfrr\b", n):
            return "Sukuk (Fixed Rate)"
        return "GoP Sukuk"
    if segment == "Government Securities":
        if "zero" in n:
            return "PIB (Zero Coupon)"
        if re.search(r"floater|floating", n) or c[3:6] == "PFL":
            return "PIB (Floating)"
        if "pib" in n or c[3:6] == "PIB":
            return "PIB (Fixed)"
        return "Government (Other)"
    if "sukuk" in n:
        return "Corporate Sukuk"
    return "TFC / Corporate Bond"


def tidy_debt_tables(tables: dict[str, pd.DataFrame], today: date | None = None) -> pd.DataFrame:
    """Combine the raw PSX debt tables into one classified, typed DataFrame."""
    today_ts = pd.Timestamp(today or date.today())
    frames = []
    for key, raw in tables.items():
        if raw is None or raw.empty:
            continue
        df = raw.copy()
        df["segment"] = SEGMENTS.get(key, "Other")
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    for col in ("issue_date", "maturity_date", "prev_coupon_date", "next_coupon_date"):
        df[col] = pd.to_datetime(df.get(col), errors="coerce")
    for col in ("coupon_rate", "face_value"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")

    df["security_code"] = df["security_code"].astype(str).str.strip()
    df["security_name"] = df["security_name"].astype(str).str.strip()
    df["instrument"] = [
        classify_instrument(n, c, s)
        for n, c, s in zip(df["security_name"], df["security_code"], df["segment"])
    ]
    df["is_government"] = df["segment"].isin(GOVERNMENT_SEGMENTS)
    df["tenor_years"] = [
        _tenor_years(n, c, i, m)
        for n, c, i, m in zip(df["security_name"], df["security_code"], df["issue_date"], df["maturity_date"])
    ]
    # A ~0% listed coupon means a discount / zero-coupon issue, not a 0% rate.
    no_coupon = df["coupon_rate"].fillna(0) < 0.05
    df.loc[no_coupon & (df["instrument"] == "PIB (Fixed)"), "instrument"] = "PIB (Zero Coupon)"
    df.loc[no_coupon & (df["instrument"] == "GoP Sukuk"), "instrument"] = "Sukuk (Discounted)"
    df.loc[no_coupon | df["instrument"].isin(DISCOUNT_TYPES), "coupon_rate"] = np.nan
    df["remaining_years"] = ((df["maturity_date"] - today_ts).dt.days / 365.25).round(2)
    df["is_matured"] = df["maturity_date"] < today_ts
    # Some listings carry only a code as their name; PSX doesn't keep their coupon current
    # (e.g. a 2023 floater still showing its 22%+ coupon), so rate estimates skip them.
    df["details_incomplete"] = df["security_name"].str.upper() == df["security_code"].str.upper()
    return df[COLUMNS].sort_values(["segment", "maturity_date"]).reset_index(drop=True)


def fetch_bonds(use_cache: bool = True) -> pd.DataFrame:
    """All PSX-listed debt securities, classified (cached on disk; stale copy if PSX is down)."""
    cached = _read_cache("debt_market")
    if use_cache and cached is not None and is_cache_fresh(cached[1]):
        raw = cached[0]
    else:
        try:
            tables = psxdata.debt_market(cache=False)
            raw = pd.concat(
                [t.assign(_table=k) for k, t in tables.items() if t is not None and not t.empty],
                ignore_index=True,
            )
            _write_cache("debt_market", raw.drop(columns=["issue_size"], errors="ignore"))
        except Exception:
            if cached is None:
                raise
            raw = cached[0]
    tables = {k: g.drop(columns="_table") for k, g in raw.groupby("_table", sort=False)}
    return tidy_debt_tables(tables)


def filter_bonds(
    df: pd.DataFrame,
    segment: str | None = None,
    instrument: str | None = None,
    query: str = "",
    include_matured: bool = False,
) -> pd.DataFrame:
    out = df if include_matured else df[~df["is_matured"]]
    if segment:
        out = out[out["segment"].str.lower() == segment.lower()]
    if instrument:
        out = out[out["instrument"].str.lower() == instrument.lower()]
    if query.strip():
        q = query.strip().lower()
        out = out[
            out["security_name"].str.lower().str.contains(q, regex=False)
            | out["security_code"].str.lower().str.contains(q, regex=False)
        ]
    return out.reset_index(drop=True)


def floater_resets(df: pd.DataFrame, today: date | None = None, days: int = 200) -> pd.DataFrame:
    """Coupon resets of floating-rate PIBs over the last ``days`` (tracks the T-bill benchmark)."""
    today_ts = pd.Timestamp(today or date.today())
    fl = df[(df["instrument"] == "PIB (Floating)") & ~df["is_matured"] & df["coupon_rate"].notna()
            & ~df["details_incomplete"]]
    fl = fl[(fl["prev_coupon_date"] <= today_ts) & (fl["prev_coupon_date"] >= today_ts - pd.Timedelta(days=days))]
    if len(fl) >= 5:  # drop coupons PSX evidently didn't update at reset (far from the pack)
        med = fl["coupon_rate"].median()
        fl = fl[(fl["coupon_rate"] - med).abs() <= 3.0]
    return fl.sort_values("prev_coupon_date").reset_index(drop=True)


def new_issue_coupons(df: pd.DataFrame) -> pd.DataFrame:
    """Coupon at issue for fixed-rate government bonds - the yield level when each was sold."""
    fixed = df[df["instrument"].isin(["PIB (Fixed)", "Sukuk (Fixed Rate)"]) & df["coupon_rate"].gt(0)
               & ~df["details_incomplete"]]
    fixed = fixed[fixed["tenor_years"].isin(CURVE_TENORS)].dropna(subset=["issue_date"])
    return fixed.sort_values("issue_date").reset_index(drop=True)


def latest_curve(df: pd.DataFrame, today: date | None = None, max_age_days: int = 730) -> pd.DataFrame:
    """Most recent fixed-rate PIB coupon per tenor: the current new-issue yield curve.

    Tenors with no issue in the last ``max_age_days`` are left out - an old coupon
    says nothing about today's rates.
    """
    today_ts = pd.Timestamp(today or date.today())
    issues = new_issue_coupons(df)
    issues = issues[issues["issue_date"] >= today_ts - pd.Timedelta(days=max_age_days)]
    pib = issues[issues["instrument"] == "PIB (Fixed)"]
    if pib.empty:
        pib = issues
    if pib.empty:
        return pd.DataFrame(columns=["tenor_years", "coupon_rate", "issue_date", "security_name"])
    latest = pib.sort_values("issue_date").groupby("tenor_years", as_index=False).tail(1)
    return latest[["tenor_years", "coupon_rate", "issue_date", "security_name"]].sort_values(
        "tenor_years"
    ).reset_index(drop=True)


def rate_snapshot(df: pd.DataFrame, today: date | None = None) -> dict[str, object]:
    """Headline interest-rate figures derived from PSX-listed debt."""
    today_ts = pd.Timestamp(today or date.today())
    resets = floater_resets(df, today=today_ts.date())
    recent = resets[resets["prev_coupon_date"] >= today_ts - pd.Timedelta(days=45)]
    basis = recent if not recent.empty else resets.tail(5)
    short_rate = float(basis["coupon_rate"].median()) if not basis.empty else None

    curve = latest_curve(df, today=today_ts.date())
    live = df[~df["is_matured"] & df["coupon_rate"].gt(0) & ~df["details_incomplete"]]
    corp = live[~live["is_government"]]
    govt_fixed = live[live["instrument"] == "PIB (Fixed)"]
    corp_avg = float(corp["coupon_rate"].mean()) if not corp.empty else None

    return {
        "as_of": today_ts.date().isoformat(),
        "floating_pib_rate": None if short_rate is None else round(short_rate, 2),
        "floating_pib_resets_used": int(len(basis)),
        "latest_reset_date": None if resets.empty else resets["prev_coupon_date"].max().date().isoformat(),
        "curve": [
            {
                "tenor_years": float(r.tenor_years),
                "coupon_rate": round(float(r.coupon_rate), 2),
                "issue_date": r.issue_date.date().isoformat(),
                "security_name": r.security_name,
            }
            for r in curve.itertuples()
        ],
        "corporate_avg_coupon": None if corp_avg is None else round(corp_avg, 2),
        "corporate_spread_vs_floating_pib": (
            None if corp_avg is None or short_rate is None else round(corp_avg - short_rate, 2)
        ),
        "govt_fixed_avg_coupon": (
            None if govt_fixed.empty else round(float(govt_fixed["coupon_rate"].mean()), 2)
        ),
        "outstanding_count": int((~df["is_matured"]).sum()),
    }


def upcoming_coupons(df: pd.DataFrame, today: date | None = None, days: int = 30) -> pd.DataFrame:
    today_ts = pd.Timestamp(today or date.today())
    live = df[~df["is_matured"] & df["coupon_rate"].gt(0)]
    due = live[(live["next_coupon_date"] >= today_ts) & (live["next_coupon_date"] <= today_ts + pd.Timedelta(days=days))]
    return due.sort_values("next_coupon_date").reset_index(drop=True)

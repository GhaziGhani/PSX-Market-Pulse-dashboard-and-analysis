"""Shared look, data loaders and building blocks for the Streamlit dashboard."""

from __future__ import annotations

from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from analysis import (
    fetch_live_index,
    fetch_many,
    fetch_stock,
    get_top_performers,
    list_available_symbols,
)
from fixed_income import fetch_bonds

# --- Palette (validated reference palette, light mode; fixed slot order) --------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#ebedf0", "#ffffff"
MAX_SERIES = len(SERIES)

SMALL_CAP_BASKET = ["TSPL", "FPRM", "DEL", "786", "BFMOD"]
SMALL_CAP_NAME = "Small-Cap Index (TSPL, FPRM, DEL, 786, BFMOD)"
DEFAULT_ETFS = ["UBLPETF", "NITGETF", "MZNPETF", "MIIETF"]
DEFAULT_STOCKS = ["OGDC", "MEBL", "LUCK", "SYS"]


@alt.theme.register("psx", enable=True)
def _psx_theme() -> alt.theme.ThemeConfig:
    font = "Inter, 'Segoe UI', system-ui, sans-serif"
    return {
        "config": {
            "background": SURFACE,
            "font": font,
            "view": {"stroke": None},
            "padding": {"top": 8, "right": 8, "bottom": 4, "left": 4},
            "title": {"color": TEXT, "fontSize": 14, "fontWeight": 600, "anchor": "start", "offset": 12},
            "axis": {
                "labelColor": TEXT_2,
                "titleColor": TEXT_2,
                "labelFontSize": 11,
                "titleFontSize": 11,
                "titleFontWeight": 500,
                "gridColor": GRID,
                "domainColor": "#d0d4d9",
                "tickColor": "#d0d4d9",
                "labelPadding": 6,
            },
            "axisX": {"grid": False},
            "legend": {
                "labelColor": TEXT,
                "titleColor": TEXT_2,
                "labelFontSize": 11,
                "titleFontSize": 11,
                "orient": "top",
                "symbolType": "circle",
                "symbolSize": 80,
            },
            "range": {"category": SERIES},
            "line": {"strokeWidth": 2},
            "point": {"size": 64, "filled": True},
            "bar": {"cornerRadiusEnd": 4},
        }
    }


# Section colours: each part of the site gets its own hero gradient and accent.
SECTION_STYLES = {
    "PSX Market Pulse": ("#0b7a5c", "#14b386"),   # Overview: PSX green
    "Equities": ("#1b64be", "#338ced"),           # blue
    "Analytics": ("#0e6b85", "#1fb3c9"),          # teal
    "Fixed income": ("#4b2fb8", "#8a6cf0"),       # violet
    "Reference": ("#334155", "#64748b"),          # slate
}
# Accent per card position in a row (categorical slots, fixed order).
CARD_ACCENTS = [SERIES[0], SERIES[2], SERIES[1], SERIES[6], SERIES[4]]


def _card_css() -> str:
    rules = []
    n = len(CARD_ACCENTS)
    for i, c in enumerate(CARD_ACCENTS, start=1):
        rules.append(
            f'[data-testid="stColumn"]:nth-child({n}n+{i}) [data-testid="stMetric"] '
            f"{{border-top: 4px solid {c}; background: linear-gradient(180deg, {c}14 0%, #ffffff 60%);}}"
        )
    return "\n".join(rules)


CSS = """
<style>
.block-container {padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1400px;}
h1 {font-weight: 700; letter-spacing: -0.02em;}
h2, h3 {font-weight: 650; letter-spacing: -0.01em;}
.hero {border-radius: 16px; padding: 1.5rem 1.8rem 1.4rem 1.8rem; margin: 0 0 1.6rem 0; color: #ffffff;
       box-shadow: 0 6px 22px rgba(15, 30, 60, 0.12); position: relative; overflow: hidden;}
.hero::after {content: ""; position: absolute; right: -60px; top: -60px; width: 240px; height: 240px;
              border-radius: 50%; background: rgba(255,255,255,0.10);}
.hero::before {content: ""; position: absolute; right: 90px; bottom: -90px; width: 180px; height: 180px;
               border-radius: 50%; background: rgba(255,255,255,0.07);}
.hero .eyebrow {display: inline-block; text-transform: uppercase; letter-spacing: 0.09em; font-size: 0.7rem;
                font-weight: 700; background: rgba(255,255,255,0.18); padding: 0.18rem 0.6rem;
                border-radius: 999px; margin-bottom: 0.55rem;}
.hero h1 {color: #ffffff; margin: 0; padding: 0; font-size: clamp(1.8rem, 3.2vw, 2.6rem); line-height: 1.15;}
.hero .page-sub {color: rgba(255,255,255,0.88); font-size: 1rem; margin-top: 0.45rem; max-width: 60rem;}
.note {color: #666666; font-size: 0.85rem;}
[data-testid="stMetric"] {background: #ffffff; box-shadow: 0 1px 3px rgba(15, 30, 60, 0.05);}
[data-testid="stMetricLabel"] p {color: #555b66; font-weight: 600; white-space: normal;}
[data-testid="stMetricValue"] {font-weight: 700; font-size: clamp(1.35rem, 2.1vw, 2rem);}
[data-testid="stMetricValue"] > div {overflow: visible; text-overflow: clip; white-space: nowrap;}
[data-testid="stMetricDelta"] div {white-space: normal;}
[data-testid="stSidebar"] {border-right: 1px solid #e3e9e6;
                           background: linear-gradient(180deg, #eef7f3 0%, #f7f9fa 45%, #f3f1fb 100%);}
[data-testid="stSidebarNav"] a[aria-current="page"] {background: rgba(11,122,92,0.12);}
[data-testid="stSidebarNav"] a[aria-current="page"] span {color: #0b7a5c; font-weight: 650;}
[data-testid="stHeading"] h3 {border-left: 5px solid #0b7a5c; padding-left: 0.7rem !important;}
[data-testid="stExpander"] details {border-left: 4px solid #8a6cf0;}
CARD_RULES
</style>
""".replace("CARD_RULES", _card_css())


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    start, end = SECTION_STYLES.get(eyebrow or "", SECTION_STYLES["PSX Market Pulse"])
    tag = f'<div class="eyebrow">{eyebrow}</div>' if eyebrow else ""
    st.markdown(
        f'<div class="hero" style="background: linear-gradient(120deg, {start} 0%, {end} 100%);">'
        f'{tag}<h1>{title}</h1><div class="page-sub">{subtitle}</div></div>',
        unsafe_allow_html=True,
    )


def color_returns(df: pd.DataFrame, cols: list[str]):
    """Styler: green for gains, red for losses, in the given numeric columns."""
    def tone(v):
        if v is None or pd.isna(v) or not isinstance(v, (int, float)):
            return ""
        return "color: #087a1c; font-weight: 600" if v > 0 else ("color: #c62828; font-weight: 600" if v < 0 else "")
    present = [c for c in cols if c in df.columns]
    sty = df.style.map(tone, subset=present)
    if "ma_signal" in df.columns:
        sty = sty.map(lambda v: {"Bullish": "color: #087a1c; font-weight: 600",
                                 "Bearish": "color: #c62828; font-weight: 600"}.get(v, "color: #8a6d00"),
                      subset=["ma_signal"])
    return sty


def chart(c: alt.Chart) -> None:
    """Render with our theme (Streamlit's own theme would override it)."""
    st.altair_chart(c, width="stretch", theme=None)


def color_scale(domain: list[str]) -> alt.Scale:
    """Colour follows the entity: slot i belongs to domain[i], independent of rank."""
    return alt.Scale(domain=domain, range=SERIES[: len(domain)])


def fmt_pct(v: float | None, digits: int = 2, signed: bool = False) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def fmt_num(v: float | None, digits: int = 2) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v:,.{digits}f}"


# --- Global state (survives page switches) --------------------------------------
PERSIST_KEYS = ("sel_etfs", "sel_stocks", "sel_small_cap", "window", "custom_range", "live_mode", "live_interval")


def keep_state() -> None:
    """Widgets on pages that aren't shown lose their state; re-assigning keeps it."""
    for k in PERSIST_KEYS:
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
    st.session_state.setdefault("refresh_bust", 0)


def bust() -> int:
    return int(st.session_state.get("refresh_bust", 0))


def live_mode() -> bool:
    return bool(st.session_state.get("live_mode", False))


def run_live(body) -> None:
    """Re-run ``body`` on a timer when Live mode is on."""
    if live_mode():
        secs = {"30s": 30, "1 min": 60, "5 min": 300}[st.session_state.get("live_interval", "1 min")]
        st.fragment(run_every=secs)(body)()
    else:
        body()


# --- Cached loaders -------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner="Loading PSX symbol list…")
def load_catalog() -> pd.DataFrame:
    return list_available_symbols()


@st.cache_data(ttl=300, show_spinner=False)
def load_history(symbols: tuple[str, ...], start: str, end: str, _bust: int = 0) -> dict[str, pd.DataFrame]:
    return fetch_many(list(symbols), start=start, end=end, skip_errors=True)


@st.cache_data(ttl=300, show_spinner=False)
def load_one(symbol: str, start: str, end: str, _bust: int = 0) -> pd.DataFrame | None:
    try:
        return fetch_stock(symbol, start=start, end=end)
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def load_live_index(name: str, live: bool, _bust: int = 0) -> pd.DataFrame:
    return fetch_live_index(name, use_cache=not live)


@st.cache_data(ttl=60, show_spinner=False)
def load_top_performers(period: str, start: str | None, end: str | None, universe: int, top_n: int,
                        live: bool, _bust: int = 0) -> pd.DataFrame:
    return get_top_performers(period=period, start=start, end=end, universe_size=universe,
                              top_n=top_n, use_cache=not live)


@st.cache_data(ttl=900, show_spinner="Loading PSX bond listings…")
def load_bonds(_bust: int = 0) -> pd.DataFrame:
    return fetch_bonds()


def catalog_maps() -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    catalog = load_catalog()
    names = dict(zip(catalog["symbol"], catalog["name"]))
    names["SMALL_CAP_IDX"] = SMALL_CAP_NAME
    labels = {s: f"{s} · {n}" for s, n in names.items()}
    return catalog, names, labels


WINDOWS = {"1D": 1, "1W": 7, "1M": 30, "3M": 91, "6M": 182, "1Y": 365, "3Y": 3 * 365, "5Y": 5 * 365, "10Y": 3652}


def window_dates() -> tuple[date, date]:
    today = date.today()
    choice = st.session_state.get("window", "1Y")
    if choice == "Custom":
        rng = st.session_state.get("custom_range")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            return rng[0], rng[1]
        return today - timedelta(days=365), today
    if choice == "1D":
        # Fetch two weeks so the last two trading days are there over weekends and holidays.
        return today - timedelta(days=14), today
    return today - timedelta(days=WINDOWS.get(choice, 365)), today

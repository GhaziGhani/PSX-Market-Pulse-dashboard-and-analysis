"""Simple, vectorized PSX data fetching and financial metric calculations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime, timedelta, timezone
import logging
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import psxdata

TRADING_DAYS = 252

# Silence noisy per-row scraper warnings (e.g. unsorted dates, OHLC flags);
# we sort chronologically and validate explicitly below.
logging.getLogger("psxdata").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="psxdata")

# --- Local disk cache ---------------------------------------------------------
# PSX returns a symbol's *entire* history per request and psxdata rate-limits to
# 2 requests/second, so re-downloading is the main cost. psxdata's own cache
# treats "today" as stale after 15 minutes (and never caches it when there is no
# trade today), so every dashboard load re-fetched every symbol. This cache keeps
# full histories on disk and only refreshes them when the market may have moved.
CACHE_DIR = Path(os.environ.get("PSX_CACHE_DIR", Path(__file__).resolve().parent / ".cache"))
PKT = timezone(timedelta(hours=5))  # Pakistan Standard Time (no DST)
SESSION_OPEN = dtime(9, 15)
SESSION_CLOSE = dtime(17, 0)  # generous: covers the Friday session and post-close settlement
INTRADAY_TTL_SECONDS = 15 * 60
CATALOG_TTL_SECONDS = 24 * 3600


def _in_session(now: datetime) -> bool:
    return now.weekday() < 5 and SESSION_OPEN <= now.time() < SESSION_CLOSE


def _last_session_close(now: datetime) -> datetime:
    """Most recent weekday session close at or before ``now`` (PKT)."""
    for back in range(8):
        day = now.date() - timedelta(days=back)
        if day.weekday() < 5:
            close = datetime.combine(day, SESSION_CLOSE, tzinfo=PKT)
            if close <= now:
                return close
    return now - timedelta(days=7)


def is_cache_fresh(fetched_at: datetime, now: datetime | None = None) -> bool:
    """Prices fetched at ``fetched_at`` are still current at ``now``.

    Fresh if fetched within the intraday TTL, or if no trading session has run
    since the fetch (e.g. evenings, weekends). Exchange holidays are ignored,
    which only costs one extra refresh.
    """
    now = (now or datetime.now(PKT)).astimezone(PKT)
    fetched_at = fetched_at.astimezone(PKT)
    if (now - fetched_at).total_seconds() < INTRADAY_TTL_SECONDS:
        return True
    if _in_session(now):
        return False
    return fetched_at >= _last_session_close(now)


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.parquet"


def _read_cache(name: str) -> tuple[pd.DataFrame, datetime] | None:
    path = _cache_path(name)
    try:
        fetched_at = datetime.fromtimestamp(path.stat().st_mtime, tz=PKT)
        return pd.read_parquet(path), fetched_at
    except Exception:
        return None


def _write_cache(name: str, df: pd.DataFrame) -> None:
    path = _cache_path(name)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        pass  # cache is best-effort


def list_available_symbols(use_cache: bool = True) -> pd.DataFrame:
    """Return all available PSX stocks and ETFs (excluding debt/TFC scrips).

    The listing changes rarely, so it is kept on disk for a day; a stale copy is
    used if PSX can't be reached.
    """
    cached = _read_cache("symbols_catalog")
    if use_cache and cached is not None:
        df, fetched_at = cached
        if (datetime.now(PKT) - fetched_at).total_seconds() < CATALOG_TTL_SECONDS:
            return df

    try:
        raw = psxdata.symbols()
        if raw is None or raw.empty:
            raise ValueError("PSX returned an empty symbol list.")
    except Exception:
        if cached is not None:
            return cached[0]
        raise

    equities = raw[~raw["is_debt"].fillna(False)].copy()
    out = equities[["symbol", "name", "sector_name", "is_etf", "is_gem"]].sort_values(
        "symbol"
    ).reset_index(drop=True)
    _write_cache("symbols_catalog", out)
    return out


def _clean_history(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)


def _load_full_history(symbol: str, use_cache: bool) -> pd.DataFrame:
    """Full OHLCV history for ``symbol`` from the local cache or PSX."""
    sym = symbol.upper()
    key = f"history_{sym}"
    cached = _read_cache(key)
    if use_cache and cached is not None and is_cache_fresh(cached[1]):
        return cached[0]

    try:
        # PSX always returns full history; bypass psxdata's cache since we keep our own.
        raw = psxdata.stocks(sym, cache=False)
    except Exception:
        if cached is not None:
            return cached[0]  # stale beats nothing when PSX is unreachable
        raise
    if raw is None or raw.empty:
        raise ValueError(f"No data returned for symbol '{symbol}'.")

    full = _clean_history(raw)
    _write_cache(key, full)
    return full


def fetch_stock(
    symbol: str,
    start: str,
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV history for a PSX symbol and sort chronologically.

    ``use_cache=False`` forces a fresh download (and refreshes the cache).
    """
    full = _load_full_history(symbol, use_cache)
    mask = full["date"] >= pd.Timestamp(start)
    if end is not None:
        mask &= full["date"] <= pd.Timestamp(end)
    out = full[mask].reset_index(drop=True)
    if out.empty:
        raise ValueError(f"No data returned for symbol '{symbol}' between {start} and {end}.")
    return out


def fetch_many(
    symbols: list[str],
    start: str,
    end: str | None = None,
    max_workers: int = 8,
    skip_errors: bool = False,
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """Fetch multiple PSX symbols concurrently using psxdata's local cache."""
    results: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            sym: pool.submit(fetch_stock, sym, start, end, use_cache) for sym in symbols
        }
        for sym, fut in futures.items():
            try:
                results[sym] = fut.result()
            except Exception:
                if not skip_errors:
                    raise
    return results


def build_equal_weight_index(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a base-100 equal-weighted index from multiple stock DataFrames."""
    if not frames:
        raise ValueError("Need at least one stock DataFrame to build an index.")

    aligned_close = pd.concat(
        {sym: df.set_index("date")["close"] for sym, df in frames.items()},
        axis=1,
    ).sort_index().ffill().dropna()

    # Normalize each stock to 100 on day 0, then take the equal-weighted mean.
    norm_close = aligned_close.div(aligned_close.iloc[0]).mul(100.0)
    idx_close = norm_close.mean(axis=1)

    # Derive proportional daily high/low from each constituent's high/low ratios.
    aligned_high = pd.concat(
        {sym: df.set_index("date")["high"] for sym, df in frames.items()},
        axis=1,
    ).reindex(aligned_close.index).ffill()
    aligned_low = pd.concat(
        {sym: df.set_index("date")["low"] for sym, df in frames.items()},
        axis=1,
    ).reindex(aligned_close.index).ffill()

    high_ratio = (aligned_high / aligned_close).mean(axis=1)
    low_ratio = (aligned_low / aligned_close).mean(axis=1)

    return pd.DataFrame(
        {
            "date": idx_close.index,
            "open": idx_close.shift(1).fillna(idx_close).values,
            "high": (idx_close * high_ratio).values,
            "low": (idx_close * low_ratio).values,
            "close": idx_close.values,
        }
    ).reset_index(drop=True)


def compute_metrics(df: pd.DataFrame, name: str, category: str) -> dict[str, object]:
    """Compute daily/annual returns, volatility, high-low, and moving averages."""
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    daily_ret = close.pct_change().dropna()
    n_days = len(daily_ret)
    if n_days == 0:
        raise ValueError(f"Not enough rows to compute returns for '{name}'.")

    total_factor = close.iloc[-1] / close.iloc[0]
    total_return = total_factor - 1.0
    annual_return = total_factor ** (TRADING_DAYS / n_days) - 1.0
    daily_std = float(daily_ret.std(ddof=1)) if n_days > 1 else 0.0
    volatility = daily_std * np.sqrt(TRADING_DAYS)
    price_std = float(close.std(ddof=1)) if len(close) > 1 else 0.0

    sma_20 = float(close.rolling(20, min_periods=1).mean().iloc[-1])
    sma_50 = float(close.rolling(50, min_periods=1).mean().iloc[-1])
    latest_close = float(close.iloc[-1])

    if latest_close > sma_20 > sma_50:
        ma_signal = "Bullish"
    elif latest_close < sma_20 < sma_50:
        ma_signal = "Bearish"
    else:
        ma_signal = "Mixed"

    daily_hl_pct = ((high - low) / low.replace(0, np.nan)).dropna().mean()
    start_dt = pd.Timestamp(df["date"].iloc[0])
    end_dt = pd.Timestamp(df["date"].iloc[-1])
    years_span = max((end_dt - start_dt).days / 365.25, 0.0)

    return {
        "symbol": name,
        "category": category,
        "days": len(df),
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "years": round(years_span, 2),
        "close": round(latest_close, 2),
        "last_daily_ret_%": round(float(daily_ret.iloc[-1] * 100), 2),
        "avg_daily_ret_%": round(float(daily_ret.mean() * 100), 3),
        "total_ret_%": round(float(total_return * 100), 2),
        "annual_ret_%": round(float(annual_return * 100), 2),
        "daily_std_%": round(daily_std * 100, 3),
        "volatility_%": round(float(volatility * 100), 2),
        "price_std": round(price_std, 2),
        "period_high": round(float(high.max()), 2),
        "period_low": round(float(low.min()), 2),
        "avg_hl_spread_%": round(float(daily_hl_pct * 100), 2),
        "sma_20": round(sma_20, 2),
        "sma_50": round(sma_50, 2),
        "ma_signal": ma_signal,
    }


def compute_day_change(
    frames: dict[str, pd.DataFrame],
    names: dict[str, str] | None = None,
    categories: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Last trading day vs the previous close for each frame, best first.

    Frames with fewer than two rows are skipped.
    """
    names, categories = names or {}, categories or {}
    rows = []
    for sym, df in frames.items():
        if len(df) < 2:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]
        low = float(last["low"])
        vol = last["volume"] if "volume" in df.columns else None
        rows.append({
            "symbol": sym,
            "name": names.get(sym, sym),
            "category": categories.get(sym, ""),
            "date": pd.Timestamp(last["date"]).date(),
            "prev_date": pd.Timestamp(prev["date"]).date(),
            "prev_close": float(prev["close"]),
            "close": float(last["close"]),
            "change": float(last["close"] - prev["close"]),
            "change_%": float((last["close"] / prev["close"] - 1) * 100) if prev["close"] else None,
            "high": float(last["high"]),
            "low": low,
            "range_%": float((last["high"] - low) / low * 100) if low else None,
            "volume": None if vol is None or pd.isna(vol) else float(vol),
        })
    if not rows:
        return pd.DataFrame(columns=["symbol", "name", "category", "date", "prev_date", "prev_close", "close",
                                     "change", "change_%", "high", "low", "range_%", "volume"])
    out = pd.DataFrame(rows).round({"change": 4, "change_%": 4, "range_%": 4})
    return out.sort_values("change_%", ascending=False).reset_index(drop=True)


def compute_series_analytics(df: pd.DataFrame) -> pd.DataFrame:
    """Return time-series columns for price, moving averages, returns, and volatility."""
    out = df[["date", "high", "low", "close"]].copy()
    out["daily_ret_%"] = out["close"].pct_change() * 100.0
    out["rolling_std_20_%"] = out["close"].pct_change().rolling(20).std() * 100.0
    out["rolling_vol_20_%"] = out["rolling_std_20_%"] * np.sqrt(TRADING_DAYS)
    out["hl_spread_%"] = ((out["high"] - out["low"]) / out["low"].replace(0, np.nan)) * 100.0
    out["sma_20"] = out["close"].rolling(20, min_periods=1).mean()
    out["sma_50"] = out["close"].rolling(50, min_periods=1).mean()
    return out


def compare_horizons(
    frames: dict[str, pd.DataFrame],
    horizons: tuple[int, ...] = (5, 10, 15),
    end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compare returns and volatility across 5Y, 10Y, and 15Y windows from cached frames."""
    rows: list[dict[str, object]] = []
    for sym, df in frames.items():
        if df.empty:
            continue
        ref_end = end_date or pd.Timestamp(df["date"].max())
        for yr in horizons:
            cutoff = ref_end - pd.DateOffset(years=yr)
            sliced = df[(df["date"] >= cutoff) & (df["date"] <= ref_end)]
            if len(sliced) < 2:
                continue
            m = compute_metrics(sliced, sym, "Horizon")
            rows.append(
                {
                    "symbol": sym,
                    "horizon": f"{yr}Y",
                    "actual_start": m["start_date"],
                    "actual_end": m["end_date"],
                    "years_available": m["years"],
                    "total_ret_%": m["total_ret_%"],
                    "annual_ret_%": m["annual_ret_%"],
                    "daily_std_%": m["daily_std_%"],
                    "volatility_%": m["volatility_%"],
                    "price_std": m["price_std"],
                    "period_high": m["period_high"],
                    "period_low": m["period_low"],
                }
            )
    return pd.DataFrame(rows)


def fetch_live_index(name: str = "ALLSHR", use_cache: bool = False) -> pd.DataFrame:
    """Fetch live PSX index constituents snapshot (e.g. ALLSHR or KSE100)."""
    df = psxdata.indices(name, cache=use_cache).copy()
    for col in ("ldcp", "current", "change", "change_pct", "volume", "market_cap_m"):
        if col in df.columns:
            cleaned = df[col].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False)
            df[col] = pd.to_numeric(cleaned, errors="coerce")
    return df


def get_top_performers(
    period: str = "day",
    start: str | None = None,
    end: str | None = None,
    universe_size: int = 30,
    top_n: int = 15,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Return top performing PSX stocks for day (live ALLSHR), month, year, or custom range."""
    period_key = period.lower().strip()
    if period_key == "day":
        snap = fetch_live_index("ALLSHR", use_cache=use_cache)
        active = snap[snap["volume"].fillna(0) > 0].dropna(subset=["change_pct"])
        cols = [
            c
            for c in ("symbol", "name", "current", "ldcp", "change", "change_pct", "volume", "market_cap_m")
            if c in active.columns
        ]
        return (
            active.sort_values("change_pct", ascending=False)
            .head(top_n)[cols]
            .reset_index(drop=True)
        )

    end_dt = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    if period_key == "month":
        start_dt = end_dt - pd.Timedelta(days=30)
    elif period_key == "year":
        start_dt = end_dt - pd.Timedelta(days=365)
    elif period_key == "custom":
        if not start:
            raise ValueError("Custom period requires a start date.")
        start_dt = pd.Timestamp(start)
    else:
        raise ValueError(f"Unsupported period '{period}'. Use day, month, year, or custom.")

    kse = fetch_live_index("KSE100", use_cache=use_cache)
    top_universe = kse.sort_values("market_cap_m", ascending=False).head(universe_size)
    name_lookup = dict(zip(top_universe["symbol"], top_universe["name"]))
    symbols = top_universe["symbol"].tolist()

    frames = fetch_many(
        symbols,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        skip_errors=True,
        use_cache=use_cache,
    )
    rows = []
    for sym, df in frames.items():
        if len(df) < 2:
            continue
        m = compute_metrics(df, sym, "Company")
        m["name"] = name_lookup.get(sym, sym)
        rows.append(m)

    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows).sort_values("total_ret_%", ascending=False).head(top_n)
    cols = [
        "symbol",
        "name",
        "close",
        "total_ret_%",
        "annual_ret_%",
        "volatility_%",
        "period_high",
        "period_low",
        "ma_signal",
        "start_date",
        "end_date",
    ]
    return res[[c for c in cols if c in res.columns]].reset_index(drop=True)


def run_checks(summary: pd.DataFrame) -> list[str]:
    """Run simple comparative checks across ETF, small-cap index, and companies."""
    notes: list[str] = []

    big = summary[summary["category"] == "Big-Cap ETF"].iloc[0]
    small = summary[summary["category"] == "Small-Cap Index"].iloc[0]
    stocks = summary[summary["category"] == "Company"]

    ret_winner = big["symbol"] if big["annual_ret_%"] >= small["annual_ret_%"] else small["symbol"]
    notes.append(
        f"[Return Test] {ret_winner} led on annualized return "
        f"({big['symbol']}: {big['annual_ret_%']}%, {small['symbol']}: {small['annual_ret_%']}%)."
    )

    vol_status = "higher" if small["volatility_%"] > big["volatility_%"] else "lower"
    notes.append(
        f"[Volatility Test] Small-Cap Index volatility ({small['volatility_%']}%) is "
        f"{vol_status} than Big-Cap ETF ({big['volatility_%']}%)."
    )

    best_stock = stocks.loc[stocks["annual_ret_%"].idxmax()]
    riskiest_stock = stocks.loc[stocks["volatility_%"].idxmax()]
    notes.append(
        f"[Top Company] {best_stock['symbol']} had the highest annual return "
        f"({best_stock['annual_ret_%']}%, MA signal: {best_stock['ma_signal']})."
    )
    notes.append(
        f"[Riskiest Company] {riskiest_stock['symbol']} had the highest volatility "
        f"({riskiest_stock['volatility_%']}%, avg daily High-Low spread: {riskiest_stock['avg_hl_spread_%']}%)."
    )

    bullish = stocks[stocks["ma_signal"] == "Bullish"]["symbol"].tolist()
    notes.append(
        f"[MA Trend Check] Bullish (Close > SMA20 > SMA50): {bullish if bullish else 'None'}."
    )
    return notes

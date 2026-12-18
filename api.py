"""FastAPI REST API exposing PSX market data, metrics, horizons, and top performers."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from psxdata.exceptions import InvalidSymbolError, PSXDataError

from analysis import (
    build_equal_weight_index,
    compare_horizons,
    compute_day_change,
    compute_metrics,
    compute_series_analytics,
    fetch_live_index,
    fetch_many,
    fetch_stock,
    get_top_performers,
    list_available_symbols,
)
from pca import pca_from_frames
from fixed_income import (
    SEGMENT_ORDER,
    fetch_bonds,
    filter_bonds,
    floater_resets,
    new_issue_coupons,
    rate_snapshot,
)

SMALL_CAP_BASKET = ["TSPL", "FPRM", "DEL", "786", "BFMOD"]

app = FastAPI(
    title="PSX Market Pulse API",
    description="REST API for Pakistan Stock Exchange (PSX) ETFs, indices, stocks, volatility, and top performers.",
    version="1.2.0",
)


# --- Error handling -------------------------------------------------------------
@app.exception_handler(InvalidSymbolError)
def _invalid_symbol(_: Request, exc: InvalidSymbolError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(PSXDataError)
def _upstream_error(_: Request, exc: PSXDataError) -> JSONResponse:
    # PSX unreachable, rate-limited, or returned something unparseable: not the caller's fault.
    return JSONResponse(
        status_code=502,
        content={"detail": f"PSX data source error ({type(exc).__name__}): {exc}"},
    )


# --- Helpers --------------------------------------------------------------------
def _parse_date(value: str | None, field: str, default: date) -> date:
    if value is None or not value.strip():
        return default
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise HTTPException(
            status_code=400, detail=f"Invalid {field} '{value}'. Use YYYY-MM-DD."
        ) from None


def _check_range(start_dt: date, end_dt: date) -> None:
    if start_dt > end_dt:
        raise HTTPException(
            status_code=400,
            detail=f"start ({start_dt}) must not be after end ({end_dt}).",
        )


def _parse_symbols(symbols: str) -> list[str]:
    sym_list = list(dict.fromkeys(s.strip().upper() for s in symbols.split(",") if s.strip()))
    if not sym_list:
        raise HTTPException(status_code=400, detail="Provide at least one symbol.")
    return sym_list


def _records(df: pd.DataFrame) -> list[dict[str, object]]:
    """DataFrame -> JSON-safe records (NaN/inf become null instead of crashing the encoder)."""
    if df.empty:
        return []
    clean = df.replace([np.inf, -np.inf], np.nan).astype(object)
    return clean.where(clean.notna(), None).to_dict(orient="records")


def _date_records(df: pd.DataFrame) -> list[dict[str, object]]:
    out = df.copy()
    for col in out.select_dtypes(include=["datetime64"]).columns:
        out[col] = out[col].dt.strftime("%Y-%m-%d")
    return _records(out)


def _json_safe(row: dict[str, object]) -> dict[str, object]:
    return {
        k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()
    }


# --- Endpoints ------------------------------------------------------------------
@app.get("/")
@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "endpoints": [
            "/api/symbols",
            "/api/live/{index_name}",
            "/api/metrics",
            "/api/day",
            "/api/pca",
            "/api/history/{symbol}",
            "/api/horizons",
            "/api/top-performers",
            "/api/bonds",
            "/api/rates",
        ],
    }


@app.get("/api/symbols")
def api_symbols(
    kind: str = Query("all", pattern="^(all|etf|stock|gem)$"),
    q: str = Query("", description="Filter by symbol, name, or sector"),
) -> dict[str, object]:
    df = list_available_symbols()
    if kind == "etf":
        df = df[df["is_etf"].fillna(False)]
    elif kind == "stock":
        df = df[~df["is_etf"].fillna(False)]
    elif kind == "gem":
        df = df[df["is_gem"].fillna(False)]

    if q.strip():
        needle = q.strip().lower()
        df = df[
            df["symbol"].str.lower().str.contains(needle, na=False, regex=False)
            | df["name"].str.lower().str.contains(needle, na=False, regex=False)
            | df["sector_name"].str.lower().str.contains(needle, na=False, regex=False)
        ]

    return {"count": len(df), "items": _records(df)}


@app.get("/api/live/{index_name}")
def api_live_index(index_name: str) -> dict[str, object]:
    name = index_name.strip().upper()
    try:
        df = fetch_live_index(name, use_cache=False)
    except PSXDataError as exc:
        if "404" in str(exc):
            raise HTTPException(
                status_code=404,
                detail=f"Unknown PSX index '{name}'. Try ALLSHR, KSE100, KSE30 or KMI30.",
            ) from exc
        raise
    return {
        "index": name,
        "count": len(df),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "items": _records(df),
    }


@app.get("/api/metrics")
def api_metrics(
    symbols: str = Query("UBLPETF,OGDC,MEBL,LUCK,SYS", description="Comma-separated PSX symbols"),
    days: int = Query(365, ge=7, le=5500),
    include_small_cap: bool = Query(True),
    live: bool = Query(False),
) -> dict[str, object]:
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=days)
    sym_list = _parse_symbols(symbols)

    fetch_list = list(dict.fromkeys(sym_list + (SMALL_CAP_BASKET if include_small_cap else [])))
    frames = fetch_many(
        fetch_list,
        start=start_dt.isoformat(),
        end=end_dt.isoformat(),
        skip_errors=True,
        use_cache=not live,
    )

    catalog = list_available_symbols()
    name_map = dict(zip(catalog["symbol"], catalog["name"]))
    etf_set = set(catalog[catalog["is_etf"].fillna(False)]["symbol"])

    rows = []
    missing = []
    for sym in sym_list:
        if sym in frames and len(frames[sym]) >= 2:
            cat = "Big-Cap ETF" if sym == "UBLPETF" else ("ETF" if sym in etf_set else "Company")
            m = compute_metrics(frames[sym], sym, cat)
            m["name"] = name_map.get(sym, sym)
            rows.append(_json_safe(m))
        else:
            missing.append(sym)

    if include_small_cap:
        basket = {s: frames[s] for s in SMALL_CAP_BASKET if s in frames and len(frames[s]) >= 2}
        if basket:
            idx_df = build_equal_weight_index(basket)
            if len(idx_df) >= 2:
                m = compute_metrics(idx_df, "SMALL_CAP_IDX", "Small-Cap Index")
                m["name"] = f"Small-Cap Index ({', '.join(basket)})"
                rows.append(_json_safe(m))

    return {
        "start": start_dt.isoformat(),
        "end": end_dt.isoformat(),
        "count": len(rows),
        "missing": missing,
        "items": rows,
    }


@app.get("/api/day")
def api_day(
    symbols: str = Query("UBLPETF,OGDC,MEBL,LUCK,SYS", description="Comma-separated PSX symbols"),
    include_small_cap: bool = Query(True),
    live: bool = Query(False),
) -> dict[str, object]:
    """Last trading day vs the previous close: change, day range and volume per symbol."""
    sym_list = _parse_symbols(symbols)
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=14)  # covers weekends and holidays
    fetch_list = list(dict.fromkeys(sym_list + (SMALL_CAP_BASKET if include_small_cap else [])))
    frames = fetch_many(fetch_list, start=start_dt.isoformat(), end=end_dt.isoformat(),
                        skip_errors=True, use_cache=not live)

    catalog = list_available_symbols()
    names = dict(zip(catalog["symbol"], catalog["name"]))
    etf_set = set(catalog[catalog["is_etf"].fillna(False)]["symbol"])
    assets = {s: frames[s] for s in sym_list if s in frames and len(frames[s]) >= 2}
    cats = {s: ("ETF" if s in etf_set else "Company") for s in assets}
    if include_small_cap:
        basket = {s: frames[s] for s in SMALL_CAP_BASKET if s in frames and len(frames[s]) >= 2}
        if basket:
            idx = build_equal_weight_index(basket)
            if len(idx) >= 2:
                assets["SMALL_CAP_IDX"] = idx
                cats["SMALL_CAP_IDX"] = "Small-Cap Index"
                names["SMALL_CAP_IDX"] = f"Small-Cap Index ({', '.join(basket)})"

    day = compute_day_change(assets, names, cats)
    for col in ("date", "prev_date"):
        day[col] = day[col].astype(str)
    up = int((day["change_%"] > 0).sum())
    down = int((day["change_%"] < 0).sum())
    return {
        "date": day["date"].max() if not day.empty else None,
        "summary": {
            "up": up,
            "down": down,
            "unchanged": int(len(day) - up - down),
            "best": None if day.empty else day.iloc[0]["symbol"],
            "worst": None if day.empty else day.iloc[-1]["symbol"],
        },
        "missing": [s for s in sym_list if s not in assets],
        "count": len(day),
        "items": _records(day),
    }


@app.get("/api/pca")
def api_pca(
    symbols: str = Query("UBLPETF,NITGETF,MZNPETF,MIIETF,OGDC,MEBL,LUCK,SYS",
                         description="Comma-separated PSX symbols (at least two)"),
    days: int = Query(365, ge=30, le=5500, description="Look-back window in calendar days"),
    standardize: bool = Query(True, description="True = correlation matrix, False = covariance matrix"),
    components: int | None = Query(None, ge=1, description="Keep only the first N components"),
    include_scores: bool = Query(False, description="Also return the transformed daily data (scores)"),
    live: bool = Query(False),
) -> dict[str, object]:
    """PCA of daily returns: eigenvalues, eigenvectors (loadings) and optionally the transformed data."""
    sym_list = _parse_symbols(symbols)
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=days)
    frames = fetch_many(sym_list, start=start_dt.isoformat(), end=end_dt.isoformat(),
                        skip_errors=True, use_cache=not live)
    frames = {s: frames[s] for s in sym_list if s in frames and len(frames[s]) >= 2}
    missing = [s for s in sym_list if s not in frames]
    try:
        res = pca_from_frames(frames, standardize=standardize)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    k = min(components or len(res.assets), len(res.assets))
    pcs = list(res.eigenvalues.index[:k])
    out: dict[str, object] = {
        "assets": res.assets,
        "missing": missing,
        "standardized": res.standardized,
        "matrix": "correlation" if res.standardized else "covariance",
        "observations": res.n_obs,
        "start": res.start.date().isoformat(),
        "end": res.end.date().isoformat(),
        "components_for_90pct": res.components_for(0.9),
        "eigenvalues": [
            {"component": pc, "eigenvalue": round(float(res.eigenvalues[pc]), 6),
             "explained_pct": round(float(res.explained[pc] * 100), 4),
             "cumulative_pct": round(float(res.explained.cumsum()[pc] * 100), 4)}
            for pc in pcs
        ],
        "eigenvectors": {
            pc: {a: round(float(v), 6) for a, v in res.loadings[pc].items()} for pc in pcs
        },
        "matrix_values": {a: {b: round(float(v), 6) for b, v in row.items()}
                          for a, row in res.covariance.iterrows()},
    }
    if include_scores:
        sc = res.scores[pcs].round(6).reset_index(names="date")
        sc["date"] = sc["date"].dt.strftime("%Y-%m-%d")
        out["scores"] = _records(sc)
    return out


@app.get("/api/history/{symbol}")
def api_history(
    symbol: str,
    start: str | None = Query(None, description="YYYY-MM-DD (default: one year before end)"),
    end: str | None = Query(None, description="YYYY-MM-DD (default: today)"),
    live: bool = Query(False),
) -> dict[str, object]:
    # Defaults are computed per request; module-level defaults froze at server start.
    end_dt = _parse_date(end, "end", date.today())
    start_dt = _parse_date(start, "start", end_dt - timedelta(days=365))
    _check_range(start_dt, end_dt)

    sym = symbol.strip().upper()
    try:
        df = fetch_stock(sym, start=start_dt.isoformat(), end=end_dt.isoformat(), use_cache=not live)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    analytics = compute_series_analytics(df)
    analytics["date"] = analytics["date"].dt.strftime("%Y-%m-%d")
    records = _records(analytics)
    return {
        "symbol": sym,
        "start": start_dt.isoformat(),
        "end": end_dt.isoformat(),
        "count": len(records),
        "items": records,
    }


@app.get("/api/horizons")
def api_horizons(
    symbols: str = Query("UBLPETF,OGDC,MEBL,LUCK,SYS"),
    live: bool = Query(False),
) -> dict[str, object]:
    end_dt = date.today()
    start_dt = date(end_dt.year - 15, end_dt.month, min(end_dt.day, 28))
    sym_list = _parse_symbols(symbols)
    frames = fetch_many(
        sym_list,
        start=start_dt.isoformat(),
        end=end_dt.isoformat(),
        skip_errors=True,
        use_cache=not live,
    )
    comp = compare_horizons(frames, horizons=(5, 10, 15))
    missing = [s for s in sym_list if s not in frames]
    return {"count": len(comp), "missing": missing, "items": _records(comp)}


@app.get("/api/top-performers")
def api_top_performers(
    period: str = Query("day", pattern="^(day|month|year|custom)$"),
    start: str | None = Query(None, description="YYYY-MM-DD, required for period=custom"),
    end: str | None = Query(None, description="YYYY-MM-DD (default: today)"),
    universe_size: int = Query(30, ge=5, le=100),
    limit: int = Query(15, ge=1, le=50),
    live: bool = Query(False),
) -> dict[str, object]:
    start_str = end_str = None
    if period != "day":
        end_dt = _parse_date(end, "end", date.today())
        end_str = end_dt.isoformat() if end else None
        if start:
            start_dt = _parse_date(start, "start", end_dt)
            _check_range(start_dt, end_dt)
            start_str = start_dt.isoformat()

    try:
        df = get_top_performers(
            period=period,
            start=start_str,
            end=end_str,
            universe_size=universe_size,
            top_n=limit,
            use_cache=not live,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "period": period,
        "count": len(df),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "items": _records(df),
    }


@app.get("/api/bonds")
def api_bonds(
    segment: str | None = Query(None, description=f"One of: {', '.join(SEGMENT_ORDER)}"),
    instrument: str | None = Query(None, description="e.g. 'PIB (Fixed)', 'PIB (Floating)', 'T-Bill', 'Sukuk (Fixed Rate)'"),
    q: str = Query("", description="Filter by security name or code"),
    include_matured: bool = Query(False),
    live: bool = Query(False),
) -> dict[str, object]:
    """PSX-listed debt: PIBs, T-bills, GoP Sukuk and corporate TFCs/sukuk."""
    df = fetch_bonds(use_cache=not live)
    if segment and segment.lower() not in {s.lower() for s in SEGMENT_ORDER}:
        raise HTTPException(status_code=400, detail=f"Unknown segment '{segment}'. Use one of: {', '.join(SEGMENT_ORDER)}.")
    out = filter_bonds(df, segment=segment, instrument=instrument, query=q, include_matured=include_matured)
    return {
        "count": len(out),
        "instruments": sorted(df["instrument"].unique().tolist()),
        "items": _date_records(out),
    }


@app.get("/api/rates")
def api_rates(live: bool = Query(False)) -> dict[str, object]:
    """Interest rates implied by PSX-listed government debt (coupon rates, not traded yields)."""
    df = fetch_bonds(use_cache=not live)
    snap = rate_snapshot(df)
    resets = floater_resets(df)[["security_name", "tenor_years", "coupon_rate", "prev_coupon_date", "next_coupon_date"]]
    issues = new_issue_coupons(df)[["security_name", "instrument", "tenor_years", "coupon_rate", "issue_date"]]
    return {
        **snap,
        "notes": (
            "floating_pib_rate = median coupon of floating-rate PIBs reset in the last 45 days "
            "(6-month T-bill benchmark plus issue spread). curve = coupon of the latest fixed-rate "
            "PIB per tenor issued in the last 2 years. SBP policy rate and KIBOR are not included."
        ),
        "floating_resets": _date_records(resets),
        "new_issue_history": _date_records(issues),
    }

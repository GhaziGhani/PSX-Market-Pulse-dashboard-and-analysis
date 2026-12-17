"""FastAPI REST API exposing PSX market data, metrics, horizons, and top performers."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from fastapi import FastAPI, HTTPException, Query

from analysis import (
    build_equal_weight_index,
    compare_horizons,
    compute_metrics,
    compute_series_analytics,
    fetch_live_index,
    fetch_many,
    fetch_stock,
    get_top_performers,
    list_available_symbols,
)

SMALL_CAP_BASKET = ["TSPL", "FPRM", "DEL", "786", "BFMOD"]

app = FastAPI(
    title="PSX Market Pulse API",
    description="REST API for Pakistan Stock Exchange (PSX) ETFs, indices, stocks, volatility, and top performers.",
    version="1.0.0",
)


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
            "/api/history/{symbol}",
            "/api/horizons",
            "/api/top-performers",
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
            df["symbol"].str.lower().str.contains(needle, na=False)
            | df["name"].str.lower().str.contains(needle, na=False)
            | df["sector_name"].str.lower().str.contains(needle, na=False)
        ]

    return {"count": len(df), "items": df.to_dict(orient="records")}


@app.get("/api/live/{index_name}")
def api_live_index(index_name: str = "ALLSHR") -> dict[str, object]:
    try:
        df = fetch_live_index(index_name.upper(), use_cache=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "index": index_name.upper(),
        "count": len(df),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "items": df.fillna(0).to_dict(orient="records"),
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
    sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]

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
    for sym in sym_list:
        if sym in frames and len(frames[sym]) >= 2:
            cat = "Big-Cap ETF" if sym == "UBLPETF" else ("ETF" if sym in etf_set else "Company")
            m = compute_metrics(frames[sym], sym, cat)
            m["name"] = name_map.get(sym, sym)
            rows.append(m)

    if include_small_cap:
        basket = {s: frames[s] for s in SMALL_CAP_BASKET if s in frames}
        if basket:
            idx_df = build_equal_weight_index(basket)
            m = compute_metrics(idx_df, "SMALL_CAP_IDX", "Small-Cap Index")
            m["name"] = "Small-Cap Index (TSPL, FPRM, DEL, 786, BFMOD)"
            rows.append(m)

    return {"start": start_dt.isoformat(), "end": end_dt.isoformat(), "items": rows}


@app.get("/api/history/{symbol}")
def api_history(
    symbol: str,
    start: str = Query((date.today() - timedelta(days=365)).isoformat()),
    end: str = Query(date.today().isoformat()),
    live: bool = Query(False),
) -> dict[str, object]:
    try:
        df = fetch_stock(symbol.upper(), start=start, end=end, use_cache=not live)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    analytics = compute_series_analytics(df)
    analytics["date"] = analytics["date"].dt.strftime("%Y-%m-%d")
    records = analytics.where(analytics.notna(), None).to_dict(orient="records")
    return {"symbol": symbol.upper(), "count": len(records), "items": records}


@app.get("/api/horizons")
def api_horizons(
    symbols: str = Query("UBLPETF,OGDC,MEBL,LUCK,SYS"),
    live: bool = Query(False),
) -> dict[str, object]:
    end_dt = date.today()
    start_dt = date(end_dt.year - 15, end_dt.month, min(end_dt.day, 28))
    sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    frames = fetch_many(
        sym_list,
        start=start_dt.isoformat(),
        end=end_dt.isoformat(),
        skip_errors=True,
        use_cache=not live,
    )
    comp = compare_horizons(frames, horizons=(5, 10, 15))
    return {"count": len(comp), "items": comp.to_dict(orient="records")}


@app.get("/api/top-performers")
def api_top_performers(
    period: str = Query("day", pattern="^(day|month|year|custom)$"),
    start: str | None = Query(None),
    end: str | None = Query(None),
    universe_size: int = Query(30, ge=5, le=100),
    limit: int = Query(15, ge=1, le=50),
    live: bool = Query(False),
) -> dict[str, object]:
    try:
        df = get_top_performers(
            period=period,
            start=start,
            end=end,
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
        "items": df.fillna(0).to_dict(orient="records"),
    }

# PSX Market Pulse (`psx-market-pulse`)

A Python + Streamlit analytics project for the **Pakistan Stock Exchange (PSX)**, built on
[`psxdata`](https://pypi.org/project/psxdata/): stocks, ETFs, an equal-weighted small-cap index,
listed bonds, and the interest rates they imply. It ships as a dashboard, a REST API and a CLI.

## Dashboard pages

| Section | Page | What it shows |
|---|---|---|
| Markets | **Overview** | KSE-100 level and 12-month trend, market breadth, today's top gainers/losers, headline rates |
| | **Stocks & ETFs** | 1D to 10Y windows (1D = last trading day vs previous close), growth-of-100 comparison, returns, volatility, high/low, SMA 20/50 trend, per-asset deep dive |
| | **Long-term returns** | 5Y / 10Y / 15Y annualised and total returns and volatility |
| | **Top movers** | Best performers today (All-Share) or over a month, a year or a custom range (top KSE-100 names) |
| Analytics | **Risk factors (PCA)** | Principal component analysis of daily returns: eigenvalues (scree chart), eigenvectors (loadings heatmap), returns transformed onto the components, CSV downloads |
| Fixed income | **Bonds** | Every PSX-listed PIB, T-bill, GoP Sukuk and corporate TFC/sukuk: filters, maturity profile, coupon vs. maturity, upcoming coupon dates |
| | **Interest rates** | Floating PIB rate (tracks the T-bill benchmark), new-issue PIB yield curve, the rate cycle since 2017, corporate spread |
| Reference | **Directory** | Every listed stock and ETF with its sector |

**About the rates:** PSX publishes bond *listing* details (coupons and dates), not traded prices, so
the rates are coupon rates:
- The floating PIB rate is the median of recent 6-monthly floater resets.
- The curve uses the latest fixed-rate PIB issued in the last two years for each tenor.

The SBP policy rate and KIBOR aren't included because the State Bank's website blocks automated access.

**About the PCA:** daily % returns of the chosen assets (on days they all traded) are centred and,
by default, standardised. The eigenvalues and eigenvectors of the resulting correlation matrix
(or covariance matrix when standardising is off) come from `numpy.linalg.eigh`, sorted largest first.
The returns are then transformed onto them: scores = X · V. PC1 is usually the market factor
(every asset loads positively); later components pick out sector or fund-style moves.

## Setup (Windows, PowerShell)
```powershell
pip install -r requirements.txt
```

## Run the dashboard
```powershell
python -m streamlit run app.py
```
Open http://localhost:8501. The theme is in `.streamlit/config.toml`.

## Run the REST API
```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Interactive docs: http://localhost:8000/docs

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status and endpoint list |
| `GET /api/symbols?kind=all\|etf\|stock\|gem&q=` | Listed stocks and ETFs |
| `GET /api/live/{index}` | Live constituents of `ALLSHR`, `KSE100`, `KSE30`, `KMI30`, … |
| `GET /api/metrics?symbols=&days=&include_small_cap=` | Returns, volatility and trend metrics (`missing` lists unknown symbols) |
| `GET /api/day?symbols=&include_small_cap=` | Last trading day vs previous close: change, day range, volume, up/down summary |
| `GET /api/pca?symbols=&days=&standardize=&components=&include_scores=` | PCA of daily returns: eigenvalues, explained variance, eigenvectors, the correlation/covariance matrix and optionally the transformed daily scores |
| `GET /api/history/{symbol}?start=&end=` | Daily prices and analytics (defaults: last 365 days) |
| `GET /api/horizons?symbols=` | 5Y / 10Y / 15Y comparison |
| `GET /api/top-performers?period=day\|month\|year\|custom` | Ranked best performers |
| `GET /api/bonds?segment=&instrument=&q=&include_matured=` | PSX-listed debt securities |
| `GET /api/rates` | Interest-rate snapshot, floater resets and new-issue coupon history |

Errors: `400` for bad input (e.g. a date not in `YYYY-MM-DD`), `404` for an unknown symbol or index,
`502` if PSX can't be reached. Add `live=true` to bypass the cache.

## Command-line report
```powershell
python main.py
```
Prints the metrics summary and automated checks, and saves `psx_summary.csv`.

## Tests
```powershell
python -m unittest test_analysis.py -v
```

## Project layout
```
app.py            Dashboard entry: navigation, sidebar, theme
views/            One file per dashboard page
ui.py             Shared chart theme, palette, cached loaders, helpers
analysis.py       Price fetching (with local cache) and equity metrics
fixed_income.py   Bond classification and interest-rate derivation
pca.py            PCA: eigen-decomposition of the return matrix and the transform
api.py            FastAPI REST API
main.py           CLI report
assets/           Logo and icon
```

## Caching
Price histories, the symbol list and bond listings are cached in `.cache/` (git-ignored; override the
location with `PSX_CACHE_DIR`):
- **During market hours** (weekdays 09:15–17:00 PKT): data refreshes every 15 minutes.
- **Outside market hours:** the cached data is reused until the next session.

If PSX can't be reached, the last cached copy is used. **Refresh data** in the sidebar clears the
dashboard's in-memory cache.

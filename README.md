# PSX Market Pulse (`psx-market-pulse`)

A lightweight Python & Streamlit analytics project using [`psxdata`](https://pypi.org/project/psxdata/) to analyze Pakistan Stock Exchange (PSX) ETFs, an equal-weighted Small-Cap Index, and individual stocks:

1. **Big-Companies ETF**: `UBLPETF` (UBL Pakistan Enterprise ETF — tracks large-cap PSX companies).
2. **Small-Companies Index**: An equal-weighted base-100 index built from active PSX small-cap stocks (`TSPL`, `FPRM`, `DEL`, `786`, `BFMOD`), since PSX currently has no standalone small-cap ETF.
3. **Individual Companies**: `OGDC`, `MEBL`, `LUCK`, `SYS` (editable in `main.py`).

## Metrics Computed
- **Daily Returns**: latest and average daily `%` return
- **Annual Returns**: annualized return (CAGR over 252 trading days)
- **Volatility**: annualized standard deviation of daily returns (`* sqrt(252)`)
- **High-Low**: period high, period low, and average daily high-low spread `%`
- **Moving Averages**: 20-day and 50-day Simple Moving Averages (`SMA_20`, `SMA_50`) + trend signal (`Bullish` / `Bearish` / `Mixed`)

## Setup & Run CLI
```bash
pip install -r requirements.txt
python main.py
```

## Run Localhost Dashboard
```bash
python -m streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

## Run REST API
```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Interactive API docs are available at `http://localhost:8000/docs`.

## Run Unit Tests
```bash
python -m unittest test_analysis.py -v
```

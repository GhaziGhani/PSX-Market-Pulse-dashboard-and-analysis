"""Run a simple PSX analysis across a Big-Cap ETF, Small-Cap Index, and companies."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from analysis import (
    build_equal_weight_index,
    compute_metrics,
    fetch_many,
    run_checks,
)

# --- Simple configuration (edit symbols or lookback days here) ---
LOOKBACK_DAYS = 365
BIG_CAP_ETF = "UBLPETF"  # UBL Pakistan Enterprise ETF (tracks large-cap UPP9 index)
SMALL_CAP_BASKET = ["TSPL", "FPRM", "DEL", "786", "BFMOD"]  # Active PSX small-cap basket
COMPANIES = ["OGDC", "MEBL", "LUCK", "SYS"]  # Individual blue-chip PSX stocks


def main() -> None:
    end = date.today()
    start = end - timedelta(days=LOOKBACK_DAYS)
    start_str, end_str = start.isoformat(), end.isoformat()

    all_symbols = [BIG_CAP_ETF, *SMALL_CAP_BASKET, *COMPANIES]
    print(f"Fetching PSX data ({start_str} to {end_str}) for {len(all_symbols)} symbols...")
    data = fetch_many(all_symbols, start=start_str, end=end_str)

    small_cap_idx = build_equal_weight_index({s: data[s] for s in SMALL_CAP_BASKET})

    rows = [
        compute_metrics(data[BIG_CAP_ETF], BIG_CAP_ETF, "Big-Cap ETF"),
        compute_metrics(small_cap_idx, "SMALL_CAP_IDX", "Small-Cap Index"),
        *[compute_metrics(data[sym], sym, "Company") for sym in COMPANIES],
    ]
    summary = pd.DataFrame(rows)

    print("\n=== PSX Metrics Summary ===")
    print(summary.to_string(index=False))

    print("\n=== Automated Checks ===")
    for line in run_checks(summary):
        print(line)

    summary.to_csv("psx_summary.csv", index=False)
    print("\nSaved results to psx_summary.csv")


if __name__ == "__main__":
    main()

"""Unit tests for PSX metric calculations and index construction."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis import (
    build_equal_weight_index,
    compare_horizons,
    compute_metrics,
    compute_series_analytics,
    get_top_performers,
    run_checks,
)


def _make_df(closes: list[float], spread: float = 0.02) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=len(closes), freq="B")
    close_arr = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close_arr,
            "high": close_arr * (1.0 + spread),
            "low": close_arr * (1.0 - spread),
            "close": close_arr,
            "volume": 10000,
        }
    )


class TestAnalysis(unittest.TestCase):
    def test_constant_growth_metrics(self) -> None:
        # 1% daily gain for 60 trading days -> predictable returns, zero volatility.
        closes = [100.0 * (1.01 ** i) for i in range(61)]
        df = _make_df(closes, spread=0.02)
        m = compute_metrics(df, "TEST", "Company")

        self.assertEqual(m["days"], 61)
        self.assertAlmostEqual(m["last_daily_ret_%"], 1.0, places=2)
        self.assertAlmostEqual(m["avg_daily_ret_%"], 1.0, places=3)
        expected_annual = ((1.01 ** 252) - 1.0) * 100.0
        self.assertAlmostEqual(m["annual_ret_%"], expected_annual, delta=0.2)
        self.assertAlmostEqual(m["volatility_%"], 0.0, places=5)
        self.assertAlmostEqual(m["daily_std_%"], 0.0, places=5)
        self.assertGreater(m["price_std"], 0.0)
        self.assertEqual(m["ma_signal"], "Bullish")
        self.assertAlmostEqual(m["period_low"], 98.0, places=2)
        self.assertAlmostEqual(m["period_high"], closes[-1] * 1.02, places=2)

    def test_moving_average_bearish_and_volatility(self) -> None:
        # Alternating down trend produces non-zero volatility and Bearish MA signal.
        closes = [200.0 - i * 1.5 + (2.0 if i % 2 == 0 else -2.0) for i in range(60)]
        df = _make_df(closes)
        m = compute_metrics(df, "BEAR", "Company")

        self.assertGreater(m["volatility_%"], 0.0)
        self.assertLess(m["sma_20"], m["sma_50"])
        self.assertEqual(m["ma_signal"], "Bearish")

    def test_equal_weight_index_base_100(self) -> None:
        a = _make_df([10.0, 11.0, 12.0])  # +10%, then +20% total
        b = _make_df([50.0, 50.0, 50.0])  # flat 0%
        idx = build_equal_weight_index({"A": a, "B": b})

        self.assertAlmostEqual(idx["close"].iloc[0], 100.0, places=5)
        self.assertAlmostEqual(idx["close"].iloc[1], 105.0, places=5)
        self.assertAlmostEqual(idx["close"].iloc[2], 110.0, places=5)
        self.assertTrue((idx["high"] >= idx["close"]).all())
        self.assertTrue((idx["low"] <= idx["close"]).all())

    def test_run_checks_outputs_all_tests(self) -> None:
        big = compute_metrics(_make_df([100.0 + i * 0.2 for i in range(60)]), "BIG_ETF", "Big-Cap ETF")
        small = compute_metrics(
            _make_df([100.0 + i * 0.5 + (3.0 if i % 2 == 0 else -3.0) for i in range(60)]),
            "SMALL_CAP_IDX",
            "Small-Cap Index",
        )
        stock = compute_metrics(_make_df([50.0 + i * 0.3 for i in range(60)]), "ABC", "Company")
        summary = pd.DataFrame([big, small, stock])

        notes = run_checks(summary)
        self.assertEqual(len(notes), 5)
        self.assertTrue(any("SMALL_CAP_IDX" in n for n in notes))
        self.assertTrue(any("ABC" in n for n in notes))

    def test_series_analytics_and_horizons(self) -> None:
        # 12 years of business-day synthetic data (~3120 rows)
        dates = pd.date_range("2015-01-01", periods=3120, freq="B")
        closes = np.array([100.0 * (1.0003 ** i) for i in range(len(dates))], dtype=float)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": closes,
                "high": closes * 1.02,
                "low": closes * 0.98,
                "close": closes,
                "volume": 10000,
            }
        )
        series = compute_series_analytics(df)
        self.assertIn("rolling_vol_20_%", series.columns)
        self.assertIn("hl_spread_%", series.columns)
        self.assertAlmostEqual(series["hl_spread_%"].iloc[-1], (1.02 - 0.98) / 0.98 * 100.0, places=3)

        horizons = compare_horizons({"TEST": df}, horizons=(5, 10, 15))
        self.assertEqual(horizons["horizon"].tolist(), ["5Y", "10Y", "15Y"])
        self.assertGreater(horizons.loc[horizons["horizon"] == "10Y", "total_ret_%"].iloc[0],
                           horizons.loc[horizons["horizon"] == "5Y", "total_ret_%"].iloc[0])

    @patch("analysis.fetch_live_index")
    def test_top_performers_day_filters_zero_volume(self, mock_live) -> None:
        mock_live.return_value = pd.DataFrame(
            {
                "symbol": ["ILLIQ", "WIN1", "WIN2"],
                "name": ["Illiquid Co", "Winner One", "Winner Two"],
                "current": [10.0, 55.0, 22.0],
                "ldcp": [8.0, 50.0, 20.0],
                "change": [2.0, 5.0, 2.0],
                "change_pct": [25.0, 10.0, 10.0],
                "volume": [0, 50000, 12000],
                "market_cap_m": [100.0, 5000.0, 3000.0],
            }
        )
        res = get_top_performers(period="day", top_n=2)
        self.assertEqual(res["symbol"].tolist(), ["WIN1", "WIN2"])

    @patch("analysis.fetch_many")
    @patch("analysis.fetch_live_index")
    def test_top_performers_month_ranks_by_return(self, mock_live, mock_many) -> None:
        mock_live.return_value = pd.DataFrame(
            {
                "symbol": ["AAA", "BBB"],
                "name": ["Alpha Ltd", "Beta Ltd"],
                "market_cap_m": [9000.0, 8000.0],
            }
        )
        mock_many.return_value = {
            "AAA": _make_df([100.0, 105.0, 110.0]),
            "BBB": _make_df([100.0, 115.0, 130.0]),
        }
        res = get_top_performers(period="month", universe_size=2, top_n=2)
        self.assertEqual(res["symbol"].tolist(), ["BBB", "AAA"])
        self.assertEqual(res["name"].iloc[0], "Beta Ltd")


if __name__ == "__main__":
    unittest.main()

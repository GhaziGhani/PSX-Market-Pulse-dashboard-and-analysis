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


class TestDayChange(unittest.TestCase):
    def test_last_day_vs_previous_close(self) -> None:
        from analysis import compute_day_change

        frames = {"UP": _make_df([100.0, 102.0, 105.06]), "DOWN": _make_df([50.0, 50.0, 49.0]),
                  "SHORT": _make_df([10.0])}
        day = compute_day_change(frames, names={"UP": "Up Co"}, categories={"UP": "Company"})
        self.assertEqual(day["symbol"].tolist(), ["UP", "DOWN"])  # best first; 1-row frame skipped
        up = day.iloc[0]
        self.assertAlmostEqual(up["change_%"], 3.0, places=4)
        self.assertAlmostEqual(up["prev_close"], 102.0)
        self.assertEqual(up["name"], "Up Co")
        self.assertAlmostEqual(day.iloc[1]["change_%"], -2.0, places=4)

    def test_day_api(self) -> None:
        from fastapi.testclient import TestClient

        import api

        catalog = pd.DataFrame({"symbol": ["OGDC", "NITGETF"], "name": ["Oil & Gas", "NIT ETF"],
                                "sector_name": ["Oil", "ETF"], "is_etf": [False, True], "is_gem": [False, False]})
        frames = {"OGDC": _make_df([100.0, 101.0]), "NITGETF": _make_df([20.0, 19.0])}
        client = TestClient(api.app, raise_server_exceptions=False)
        with patch.object(api, "fetch_many", return_value=frames), \
                patch.object(api, "list_available_symbols", return_value=catalog):
            res = client.get("/api/day?symbols=OGDC,NITGETF,NOPE&include_small_cap=false")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["summary"], {"up": 1, "down": 1, "unchanged": 0, "best": "OGDC", "worst": "NITGETF"})
        self.assertEqual(body["missing"], ["NOPE"])
        self.assertEqual(body["items"][1]["category"], "ETF")


class TestPCA(unittest.TestCase):
    """Eigen-decomposition and transform, checked against linear-algebra identities."""

    @staticmethod
    def _returns(n: int = 300, seed: int = 7) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        market = rng.normal(0, 1.5, n)
        return pd.DataFrame({
            "A": market + rng.normal(0, 0.3, n),
            "B": market + rng.normal(0, 0.3, n),
            "C": 0.8 * market + rng.normal(0, 0.4, n),
            "D": rng.normal(0, 1.0, n),  # unrelated to the market
        }, index=pd.date_range("2025-01-01", periods=n, freq="B"))

    def test_eigen_identities_and_transform(self) -> None:
        from pca import run_pca

        for standardize in (True, False):
            res = run_pca(self._returns(), standardize=standardize)
            c, v, lam = res.covariance.to_numpy(), res.loadings.to_numpy(), res.eigenvalues.to_numpy()
            self.assertTrue(np.allclose(c @ v, v * lam))                       # C v = lambda v
            self.assertTrue(np.allclose(v.T @ v, np.eye(4)))                   # orthonormal
            self.assertTrue(np.all(np.diff(lam) <= 1e-12))                      # sorted, largest first
            self.assertTrue(np.allclose(res.scores.var(ddof=1).to_numpy(), lam))  # var(scores) = lambda
            scores_corr = np.corrcoef(res.scores.to_numpy().T)
            self.assertTrue(np.allclose(scores_corr, np.eye(4), atol=1e-8))   # uncorrelated
            self.assertTrue(np.allclose(res.reconstruct().to_numpy(), self._returns().to_numpy()))
            self.assertAlmostEqual(float(res.explained.sum()), 1.0)

    def test_standardised_eigenvalues_sum_to_asset_count(self) -> None:
        from pca import run_pca

        res = run_pca(self._returns(), standardize=True)
        self.assertAlmostEqual(float(res.eigenvalues.sum()), 4.0)
        self.assertTrue(np.allclose(np.diag(res.covariance), 1.0))

    def test_market_factor_found(self) -> None:
        from pca import run_pca

        res = run_pca(self._returns(), standardize=True)
        pc1 = res.loadings["PC1"]
        self.assertTrue((pc1[["A", "B", "C"]] > 0.5).all())   # common factor, positive by convention
        self.assertLess(abs(pc1["D"]), 0.2)                    # the unrelated asset barely loads
        self.assertGreater(res.explained["PC1"], 0.6)
        cum = res.explained.cumsum().to_numpy()
        for share in (0.5, 0.9, 0.99, 1.0):
            k = res.components_for(share)
            self.assertGreaterEqual(cum[k - 1], share - 1e-9)            # k components are enough
            if k > 1:
                self.assertLess(cum[k - 2], share)                        # k - 1 are not

    def test_matches_numpy_svd(self) -> None:
        from pca import run_pca

        r = self._returns()
        res = run_pca(r, standardize=False)
        x = (r - r.mean()).to_numpy()
        sv = np.linalg.svd(x, compute_uv=False) ** 2 / (len(r) - 1)
        self.assertTrue(np.allclose(sv, res.eigenvalues.to_numpy()))

    def test_rejects_bad_input(self) -> None:
        from pca import run_pca

        with self.assertRaises(ValueError):
            run_pca(self._returns()[["A"]])            # one asset
        with self.assertRaises(ValueError):
            run_pca(self._returns().head(10))          # too few days
        flat = self._returns().assign(D=0.0)
        with self.assertRaises(ValueError):
            run_pca(flat)                              # an asset that never moves

    def test_pca_api(self) -> None:
        from fastapi.testclient import TestClient

        import api

        rng = np.random.default_rng(1)
        m = rng.normal(0, 0.01, 60).cumsum()
        frames = {s: _make_df(list(100 * np.exp(m + rng.normal(0, 0.003, 60).cumsum()))) for s in ("X", "Y", "Z")}
        client = TestClient(api.app, raise_server_exceptions=False)
        with patch.object(api, "fetch_many", return_value=frames):
            res = client.get("/api/pca?symbols=X,Y,Z,NOPE&components=2&include_scores=true")
            one = client.get("/api/pca?symbols=X")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["missing"], ["NOPE"])
        self.assertEqual([e["component"] for e in body["eigenvalues"]], ["PC1", "PC2"])
        self.assertEqual(set(body["eigenvectors"]["PC1"]), {"X", "Y", "Z"})
        self.assertEqual(len(body["scores"]), 59)
        self.assertEqual(one.status_code, 400)


class TestCacheFreshness(unittest.TestCase):
    """Cached prices are reused unless a trading session may have changed them."""

    @staticmethod
    def _pkt(y: int, mo: int, d: int, h: int, mi: int = 0):
        from datetime import datetime

        from analysis import PKT

        return datetime(y, mo, d, h, mi, tzinfo=PKT)

    def test_recent_fetch_is_fresh_even_in_session(self) -> None:
        from analysis import is_cache_fresh

        # Thursday 2026-12-17, 11:00 vs 11:10 (market open)
        self.assertTrue(is_cache_fresh(self._pkt(2026, 12, 17, 11), self._pkt(2026, 12, 17, 11, 10)))

    def test_old_fetch_is_stale_in_session(self) -> None:
        from analysis import is_cache_fresh

        self.assertFalse(is_cache_fresh(self._pkt(2026, 12, 17, 10), self._pkt(2026, 12, 17, 11)))

    def test_after_close_fetch_stays_fresh_overnight_and_weekend(self) -> None:
        from analysis import is_cache_fresh

        fetched = self._pkt(2026, 12, 18, 18)  # Friday evening
        self.assertTrue(is_cache_fresh(fetched, self._pkt(2026, 12, 18, 23)))
        self.assertTrue(is_cache_fresh(fetched, self._pkt(2026, 12, 20, 12)))  # Sunday
        self.assertFalse(is_cache_fresh(fetched, self._pkt(2026, 12, 21, 10)))  # Monday session

    def test_fetch_during_session_is_stale_after_close(self) -> None:
        from analysis import is_cache_fresh

        # Fetched 14:00 Thursday; by 20:00 the closing prices have changed it.
        self.assertFalse(is_cache_fresh(self._pkt(2026, 12, 17, 14), self._pkt(2026, 12, 17, 20)))


class TestApi(unittest.TestCase):
    """REST API behaviour with PSX calls mocked out (no network)."""

    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient

        import api

        cls.api = api
        cls.client = TestClient(api.app, raise_server_exceptions=False)

    def test_history_defaults_follow_today(self) -> None:
        from datetime import date, timedelta

        with patch.object(self.api, "fetch_stock", return_value=_make_df([100.0, 101.0, 102.0])) as m:
            res = self.client.get("/api/history/ogdc")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["symbol"], "OGDC")
        self.assertEqual(body["end"], date.today().isoformat())
        self.assertEqual(body["start"], (date.today() - timedelta(days=365)).isoformat())
        self.assertEqual(m.call_args.kwargs["end"], date.today().isoformat())

    def test_history_rejects_bad_dates_with_400(self) -> None:
        with patch.object(self.api, "fetch_stock") as m:
            bad = self.client.get("/api/history/OGDC?start=garbage")
            backwards = self.client.get("/api/history/OGDC?start=2026-12-10&end=2026-12-01")
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(backwards.status_code, 400)
        m.assert_not_called()

    def test_history_nan_and_inf_serialize_as_null(self) -> None:
        df = _make_df([100.0, 101.0, 102.0])
        df.loc[1, "low"] = 0.0  # makes hl_spread_% inf/NaN
        with patch.object(self.api, "fetch_stock", return_value=df):
            res = self.client.get("/api/history/OGDC")
        self.assertEqual(res.status_code, 200)
        self.assertIsNone(res.json()["items"][1]["hl_spread_%"])

    def test_metrics_reports_missing_symbols(self) -> None:
        catalog = pd.DataFrame(
            {"symbol": ["OGDC"], "name": ["Oil & Gas"], "sector_name": ["Oil"], "is_etf": [False], "is_gem": [False]}
        )
        with patch.object(self.api, "fetch_many", return_value={"OGDC": _make_df([100.0, 101.0, 103.0])}), \
                patch.object(self.api, "list_available_symbols", return_value=catalog):
            res = self.client.get("/api/metrics?symbols=OGDC,NOPE&include_small_cap=false")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual([r["symbol"] for r in body["items"]], ["OGDC"])
        self.assertEqual(body["missing"], ["NOPE"])

    def test_psx_outage_returns_502(self) -> None:
        from psxdata.exceptions import PSXConnectionError

        with patch.object(self.api, "list_available_symbols", side_effect=PSXConnectionError("down")):
            res = self.client.get("/api/symbols")
        self.assertEqual(res.status_code, 502)


class TestFixedIncome(unittest.TestCase):
    """Bond classification and rate derivation on a small synthetic PSX debt listing."""

    TODAY = "2026-12-18"

    @classmethod
    def setUpClass(cls) -> None:
        from datetime import date

        from fixed_income import tidy_debt_tables

        def row(code, name, coupon, issue, maturity, prev=None, nxt=None):
            return {"security_code": code, "security_name": name, "face_value": 5000.0, "issue_date": issue,
                    "maturity_date": maturity, "coupon_rate": coupon, "prev_coupon_date": prev,
                    "next_coupon_date": nxt}

        tables = {
            "table_0": pd.DataFrame([
                row("P03GHS240327", "3-Month Dis Hybrid Sukuk Mat-24-Mar-27", 0.0, "2026-12-24", "2027-03-24"),
                row("P05GVR010131", "5 Yr Variable Rental Rate - Mat.01-01-31", 11.7, "2026-01-01", "2031-01-01"),
            ]),
            "table_2": pd.DataFrame([
                row("HBLTFC9", "Habib Bank(TFC9)", 12.5, "2024-01-01", "2034-01-01"),
            ]),
            "table_3": pd.DataFrame([
                row("PK12TB241226", "12 Month Treasuy Bills Mat 24-Dec-26", 0.0, "2025-12-24", "2026-12-24"),
                row("P02PIB150128", "2-Year PIB Fixed Mat. Date 15-Jan-28", 0.0, "2026-01-15", "2028-01-15"),
                row("P03PIB190529", "3 Year PIB Fixed -Mat 19-May-29", 12.0, "2026-05-19", "2029-05-19"),
                row("P10PIB190536", "10 Year PIB Fixed Mat - 19-May-36", 12.5, "2026-05-19", "2036-05-19"),
                row("P15PIB160435", "15 Year PIB Fixed - Mat.16-Apr-35", 10.4, "2020-04-16", "2035-04-16"),
                row("P05PFL141228", "5 Year PIB Floater - Mat.14-Dec-28", 11.9, "2023-12-14", "2028-12-14",
                    "2026-12-14", "2027-06-14"),
                row("P10PFL180630", "10 Year PIB Floater - Mat.18-Jun-30", 11.6, "2020-06-18", "2030-06-18",
                    "2026-12-01", "2027-06-01"),
                row("P05PFL191028", "P05PFL191028", 22.85, "2023-10-19", "2028-10-19", "2026-12-10", "2027-04-19"),
                row("P03PFL010126", "3 Year PIB Floater - Mat.01-Jan-26", 21.0, "2023-01-01", "2026-01-01",
                    "2025-07-01", "2026-01-01"),
            ]),
        }
        cls.df = tidy_debt_tables(tables, today=date.fromisoformat(cls.TODAY))

    def _row(self, code: str) -> pd.Series:
        return self.df[self.df["security_code"] == code].iloc[0]

    def test_classification_and_tenor(self) -> None:
        self.assertEqual(self._row("PK12TB241226")["instrument"], "T-Bill")  # typo in PSX name
        self.assertEqual(self._row("P02PIB150128")["instrument"], "PIB (Zero Coupon)")  # 0% "fixed"
        self.assertEqual(self._row("P03GHS240327")["instrument"], "Sukuk (Discounted)")
        self.assertEqual(self._row("P05GVR010131")["instrument"], "Sukuk (Variable Rate)")
        self.assertEqual(self._row("P05PFL141228")["instrument"], "PIB (Floating)")
        self.assertEqual(self._row("HBLTFC9")["instrument"], "TFC / Corporate Bond")
        self.assertAlmostEqual(self._row("P03GHS240327")["tenor_years"], 0.25)
        self.assertEqual(self._row("P10PIB190536")["tenor_years"], 10.0)
        self.assertEqual(self._row("P05PFL191028")["tenor_years"], 5.0)  # from the code

    def test_discount_instruments_have_no_coupon(self) -> None:
        for code in ("PK12TB241226", "P02PIB150128", "P03GHS240327"):
            self.assertTrue(pd.isna(self._row(code)["coupon_rate"]), code)

    def test_matured_and_incomplete_flags(self) -> None:
        self.assertTrue(self._row("P03PFL010126")["is_matured"])
        self.assertFalse(self._row("P10PIB190536")["is_matured"])
        self.assertTrue(self._row("P05PFL191028")["details_incomplete"])

    def test_rate_snapshot_uses_only_recent_reliable_data(self) -> None:
        from fixed_income import rate_snapshot

        snap = rate_snapshot(self.df, today=pd.Timestamp(self.TODAY).date())
        # Only the two named, current floaters count: median of 11.9 and 11.6.
        self.assertEqual(snap["floating_pib_rate"], 11.75)
        self.assertEqual(snap["floating_pib_resets_used"], 2)
        # The 2020 15-year issue is too old to describe today's curve.
        self.assertEqual([c["tenor_years"] for c in snap["curve"]], [3.0, 10.0])
        self.assertEqual(snap["corporate_avg_coupon"], 12.5)
        self.assertEqual(snap["corporate_spread_vs_floating_pib"], 0.75)

    def test_bonds_and_rates_api(self) -> None:
        from fastapi.testclient import TestClient

        import api

        client = TestClient(api.app, raise_server_exceptions=False)
        with patch.object(api, "fetch_bonds", return_value=self.df):
            bonds = client.get("/api/bonds?segment=Government%20Securities&instrument=PIB%20(Fixed)")
            bad = client.get("/api/bonds?segment=nope")
            rates = client.get("/api/rates")
        self.assertEqual(bonds.status_code, 200)
        self.assertEqual({i["security_code"] for i in bonds.json()["items"]}, {"P03PIB190529", "P10PIB190536",
                                                                               "P15PIB160435"})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(rates.status_code, 200)
        self.assertIn("floating_pib_rate", rates.json())


if __name__ == "__main__":
    unittest.main()

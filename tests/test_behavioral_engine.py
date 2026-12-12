import unittest
import numpy as np
import pandas as pd
from src.behavioral_engine.features import build_candle_features, build_tick_features
from src.behavioral_engine.crowd_behavior import classify_crowd_behavior
from src.behavioral_engine.pattern_discovery import discover_recurring_patterns


class BehavioralEngineTests(unittest.TestCase):
    def test_tick_aggregation_handles_empty_last(self):
        idx = pd.to_datetime(["2024-01-01 00:00:00.1", "2024-01-01 00:00:10.1", "2024-01-01 00:00:20.1", "2024-01-01 00:01:00.1"])
        ticks = pd.DataFrame({"BID": [1.1, 1.1001, 1.1002, 1.1003], "ASK": [1.1002, 1.1003, 1.1004, 1.1005], "LAST": [np.nan]*4}, index=idx)
        out = build_tick_features(ticks)
        self.assertEqual(int(out.iloc[0].tick_count), 3)
        self.assertAlmostEqual(out.iloc[0].spread_median, .0002)
        self.assertGreater(out.iloc[0].tick_imbalance, 0)

    def test_candle_features_and_invalid_ohlc(self):
        idx = pd.date_range("2024-01-01", periods=30, freq="min")
        close = np.linspace(1.1, 1.103, 30)
        candles = pd.DataFrame({"OPEN": close-.00005, "HIGH": close+.0001, "LOW": close-.0001, "CLOSE": close, "TICKVOL": np.arange(30)+10}, index=idx)
        out = build_candle_features(candles)
        self.assertIn("momentum_3", out)
        self.assertTrue(np.isfinite(out.to_numpy()).all())
        candles.loc[idx[0], "HIGH"] = 1.0
        with self.assertRaises(ValueError):
            build_candle_features(candles)

    def test_behavior_labels(self):
        idx = pd.date_range("2024-01-01", periods=40, freq="min")
        f = pd.DataFrame({"return_1": np.r_[np.zeros(5), np.full(35, .001)], "tick_imbalance": .8, "tick_rate": 10.0}, index=idx)
        out = classify_crowd_behavior(f, lookback=5)
        self.assertEqual(out.iloc[3].behavior, "NEUTRAL")
        self.assertEqual(out.iloc[-1].behavior, "BULLISH_HERD_LIKE")

    def test_pattern_discovery(self):
        idx = pd.date_range("2024-01-01", periods=100, freq="min")
        f = pd.DataFrame({"return_1": np.sin(np.arange(100))*.001, "body_ratio": np.sin(np.arange(100)),
            "upper_wick_ratio": .2, "lower_wick_ratio": .2, "range_expansion": 1.0,
            "momentum_3": np.cos(np.arange(100))*.001, "volatility_5": .0001}, index=idx)
        close = pd.Series(1.1 + np.arange(100)*.00001, index=idx)
        rows, patterns = discover_recurring_patterns(f, close, horizon=3, min_occurrences=2)
        self.assertTrue(rows.future_return.tail(3).isna().all())
        self.assertGreater(len(patterns), 0)


if __name__ == "__main__":
    unittest.main()

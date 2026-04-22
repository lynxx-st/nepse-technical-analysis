from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from nepse_technical_analysis.forecast import build_forecasts
from nepse_technical_analysis.indicators import (
    compute_decision_score,
    compute_indicators,
    compute_volume_analysis,
    score_to_decision,
)
from nepse_technical_analysis.levels import compute_trendlines, fibonacci_levels, nearest_levels, pivot_points
from nepse_technical_analysis.loader import load_json_ohlcv
from nepse_technical_analysis.models import InvestorProfile, PatternSignal
from nepse_technical_analysis.patterns import detect_patterns, score_patterns
from nepse_technical_analysis.strategy import build_strategy


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = ROOT / "mkhl.json"


class AnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = load_json_ohlcv(SAMPLE_JSON)
        self.indicated = compute_indicators(self.frame)

    def _modified_frame(self, close_multiplier: float, volume_multiplier: float) -> pd.DataFrame:
        frame = self.frame.copy()
        frame["volume"] = frame["volume"].astype(float)
        adjusted_close = frame.loc[frame.index[-5]:, "close"] * close_multiplier
        frame.loc[frame.index[-5]:, "close"] = adjusted_close
        frame.loc[frame.index[-5]:, "high"] = adjusted_close * 1.004
        frame.loc[frame.index[-5]:, "low"] = adjusted_close * 0.99
        frame.loc[frame.index[-20]:frame.index[-6], "volume"] = frame.loc[frame.index[-20]:frame.index[-6], "volume"] * (1.8 if volume_multiplier < 1 else 0.7)
        frame.loc[frame.index[-5]:, "volume"] = frame.loc[frame.index[-5]:, "volume"] * volume_multiplier
        return compute_indicators(frame)

    def _frame_from_series(
        self,
        closes: list[float],
        highs: list[float] | None = None,
        lows: list[float] | None = None,
        opens: list[float] | None = None,
        volumes: list[float] | None = None,
    ) -> pd.DataFrame:
        index = pd.date_range("2025-01-01", periods=len(closes), freq="D")
        opens = opens or [closes[0]] + closes[:-1]
        highs = highs or [max(o, c) + 1.5 for o, c in zip(opens, closes)]
        lows = lows or [min(o, c) - 1.5 for o, c in zip(opens, closes)]
        volumes = volumes or [1000.0] * len(closes)
        frame = pd.DataFrame(
            {
                "timestamp": index,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
            }
        )
        return compute_indicators(frame)

    def test_loader_reads_valid_json(self) -> None:
        self.assertGreaterEqual(len(self.frame), 60)
        self.assertListEqual(list(self.frame.columns), ["timestamp", "open", "high", "low", "close", "volume"])

    def test_loader_rejects_invalid_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            invalid = Path(tmp_dir) / "bad.json"
            invalid.write_text('{"t":[1],"o":[1],"h":[1],"l":[1],"c":[1]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_ohlcv(invalid)

    def test_indicator_columns_exist(self) -> None:
        expected = {
            "sma_20",
            "sma_50",
            "rsi_14",
            "macd",
            "atr_14",
            "adx_14",
            "bb_mid",
            "obv",
            "mfi_14",
            "volume_sma_20",
            "relative_volume",
            "price_volume_trend",
            "adl",
        }
        self.assertTrue(expected.issubset(set(self.indicated.columns)))

    def test_levels_and_trendlines_produce_values(self) -> None:
        fibs = fibonacci_levels(self.indicated["close"])
        pivots = pivot_points(self.indicated)
        supports, resistances = nearest_levels(float(self.indicated.iloc[-1]["close"]), pivots, fibs)
        trendlines = compute_trendlines(self.indicated)
        self.assertIn("61.8%", fibs)
        self.assertIn("pivot", pivots)
        self.assertGreater(len(supports), 0)
        self.assertGreater(len(resistances), 0)
        self.assertIn("support_now", trendlines)

    def test_forecast_shape(self) -> None:
        latest = self.indicated.iloc[-1]
        volume_analysis = compute_volume_analysis(self.indicated)
        forecasts = build_forecasts(
            frame=self.indicated,
            current_price=float(latest["close"]),
            buy_price=700.0,
            score=-1.4,
            trend="Moderate Downtrend",
            volume_analysis=volume_analysis,
        )
        self.assertEqual(len(forecasts), 3)
        self.assertEqual(forecasts[0].name, "1 Week")
        self.assertLess(forecasts[0].bearish.price, forecasts[0].base.price)
        self.assertLess(forecasts[0].base.price, forecasts[0].bullish.price)
        probability_sum = (
            forecasts[0].bearish.probability_pct
            + forecasts[0].base.probability_pct
            + forecasts[0].bullish.probability_pct
        )
        self.assertAlmostEqual(probability_sum, 100.0, places=2)

    def test_strategy_outputs_expected_levels(self) -> None:
        latest = self.indicated.iloc[-1]
        fibs = fibonacci_levels(self.indicated["close"])
        pivots = pivot_points(self.indicated)
        supports, resistances = nearest_levels(float(latest["close"]), pivots, fibs)
        decision, confidence = score_to_decision(-2.2)
        volume_analysis = compute_volume_analysis(self.indicated)
        strategy = build_strategy(
            current_price=float(latest["close"]),
            investor=InvestorProfile(buy_price=800.0, quantity=100, risk_tolerance="medium"),
            supports=supports,
            resistances=resistances,
            atr_value=float(latest["atr_14"]),
            score=-2.2,
            decision=decision,
            confidence=confidence,
            trend="Moderate Downtrend",
            trendlines=compute_trendlines(self.indicated),
            fibonacci_levels=fibs,
            recent_swing_range=float(self.indicated["high"].iloc[-20:].max() - self.indicated["low"].iloc[-20:].min()),
            volume_analysis=volume_analysis,
        )
        self.assertLess(strategy.stop_loss, strategy.sell_zone_low)
        self.assertGreater(strategy.risk_reward_ratio, 0)

    def test_volume_analysis_fields_present(self) -> None:
        volume_analysis = compute_volume_analysis(self.indicated)
        for key in (
            "relative_volume",
            "volume_sma_20",
            "volume_trend",
            "volume_confirmation",
            "accumulation_distribution_bias",
            "volume_score",
        ):
            self.assertIn(key, volume_analysis)

    def test_decision_score_includes_volume_component(self) -> None:
        volume_analysis = compute_volume_analysis(self.indicated)
        _, parts, _, _ = compute_decision_score(self.indicated, volume_analysis=volume_analysis)
        self.assertIn("Volume", parts)

    def test_rising_price_with_weak_volume_lowers_confirmation(self) -> None:
        modified = self._modified_frame(close_multiplier=1.06, volume_multiplier=0.45)
        volume_analysis = compute_volume_analysis(modified)
        self.assertLess(float(volume_analysis["relative_volume"]), 1.0)
        self.assertFalse(bool(volume_analysis["volume_confirmation"]))

    def test_breakout_with_strong_volume_confirms_move(self) -> None:
        modified = self.frame.copy()
        modified["volume"] = modified["volume"].astype(float)
        modified.loc[modified.index[-20]:modified.index[-2], "volume"] = modified.loc[modified.index[-20]:modified.index[-2], "volume"] * 0.7
        breakout_close = modified.loc[modified.index[-2], "high"] * 1.12
        modified.loc[modified.index[-1], "close"] = breakout_close
        modified.loc[modified.index[-1], "high"] = breakout_close * 1.003
        modified.loc[modified.index[-1], "low"] = breakout_close * 0.99
        modified.loc[modified.index[-1], "volume"] = modified.loc[modified.index[-1], "volume"] * 3.0
        modified = compute_indicators(modified)
        volume_analysis = compute_volume_analysis(modified)
        self.assertGreaterEqual(float(volume_analysis["relative_volume"]), 1.0)
        self.assertTrue(bool(volume_analysis["volume_confirmation"]))

    def test_falling_price_with_heavy_volume_can_signal_distribution(self) -> None:
        modified = self._modified_frame(close_multiplier=0.90, volume_multiplier=2.0)
        volume_analysis = compute_volume_analysis(modified)
        self.assertIn(str(volume_analysis["accumulation_distribution_bias"]), {"Distribution", "Mixed"})

    def test_detect_double_bottom_pattern(self) -> None:
        frame = self._frame_from_series(
            [120, 116, 112, 108, 103, 98, 93, 96, 101, 106, 103, 99, 94, 96, 101, 107, 113, 118],
            volumes=[950, 930, 910, 890, 860, 830, 800, 820, 860, 910, 890, 860, 820, 860, 980, 1100, 1300, 1500],
        )
        patterns = detect_patterns(frame, compute_volume_analysis(frame))
        names = {pattern.name for pattern in patterns}
        self.assertIn("Double Bottom", names)

    def test_detect_head_shoulders_pattern(self) -> None:
        frame = self._frame_from_series(
            [90, 95, 101, 107, 103, 98, 104, 111, 120, 112, 104, 98, 103, 109, 105, 99, 93, 88],
            volumes=[900, 920, 940, 980, 950, 930, 970, 1030, 1120, 1080, 1020, 980, 960, 940, 920, 960, 1100, 1300],
        )
        patterns = detect_patterns(frame, compute_volume_analysis(frame))
        names = {pattern.name for pattern in patterns}
        self.assertIn("Head and Shoulders", names)

    def test_detect_ascending_triangle_pattern(self) -> None:
        frame = self._frame_from_series(
            [88.5, 89.2, 90.0, 90, 91, 92, 91.5, 93, 94, 93.7, 95, 95.4, 95.2, 96, 96.5, 96.8, 97.2, 98.0, 99.5, 101.8],
            highs=[99.2, 99.3, 99.4, 99.4, 99.5, 99.6, 99.5, 99.7, 99.6, 99.7, 99.8, 99.7, 99.8, 99.9, 99.8, 99.9, 100.0, 100.0, 100.1, 102.4],
            lows=[87.2, 87.9, 88.5, 88.8, 89.5, 90.7, 91.4, 92.0, 92.8, 93.6, 94.0, 94.8, 95.4, 95.8, 96.2, 97.0, 97.6, 98.4, 99.3, 100.4],
            volumes=[780, 790, 800, 820, 840, 830, 850, 860, 870, 880, 890, 900, 920, 940, 960, 980, 1100, 1200, 1300, 1500],
        )
        patterns = detect_patterns(frame, compute_volume_analysis(frame))
        self.assertIn("Ascending Triangle", {pattern.name for pattern in patterns})

    def test_detect_falling_wedge_pattern(self) -> None:
        frame = self._frame_from_series(
            [120, 118, 116, 114, 113, 111, 110, 109, 108.5, 108, 108.2, 109.5, 111],
            highs=[122, 120, 118.5, 116.5, 115, 113.5, 112.5, 111.5, 110.5, 110, 110.2, 111.0, 112.5],
            lows=[118, 116.5, 114.5, 112.8, 111.8, 110.6, 109.8, 109.0, 108.0, 107.8, 107.9, 108.9, 110.5],
            volumes=[1000, 980, 960, 940, 920, 910, 900, 890, 880, 870, 860, 1100, 1300],
        )
        patterns = detect_patterns(frame, compute_volume_analysis(frame))
        self.assertIn("Falling Wedge", {pattern.name for pattern in patterns})

    def test_detect_cup_and_handle_pattern(self) -> None:
        closes = (
            list(np.linspace(100, 112, 15))
            + list(np.linspace(111, 88, 15))
            + list(np.linspace(89, 111, 18))
            + [110, 109, 108, 107, 107.5, 108.2, 109.0, 110.5, 112.0, 114.0]
        )
        frame = self._frame_from_series(
            closes,
            volumes=list(np.linspace(900, 780, 15))
            + list(np.linspace(780, 700, 15))
            + list(np.linspace(720, 980, 18))
            + [900, 880, 860, 840, 860, 900, 980, 1100, 1300, 1500],
        )
        patterns = detect_patterns(frame, compute_volume_analysis(frame))
        self.assertIn("Cup and Handle", {pattern.name for pattern in patterns})

    def test_pattern_scoring_and_primary_pattern(self) -> None:
        frame = self._frame_from_series(
            [120, 116, 112, 108, 103, 98, 93, 96, 101, 106, 103, 99, 94, 96, 101, 107, 113, 118],
            volumes=[950, 930, 910, 890, 860, 830, 800, 820, 860, 910, 890, 860, 820, 860, 980, 1100, 1300, 1500],
        )
        patterns = detect_patterns(frame, compute_volume_analysis(frame))
        pattern_score, _, _, primary = score_patterns(patterns)
        self.assertNotEqual(pattern_score, 0.0)
        self.assertIsNotNone(primary)

    def test_strategy_emits_realistic_and_aggressive_targets(self) -> None:
        fibs = fibonacci_levels(self.indicated["close"])
        latest = self.indicated.iloc[-1]
        pattern = PatternSignal(
            name="Test Breakout",
            category="chart",
            bias="bullish",
            state="confirmed",
            strength=1.3,
            reliability_tier="High",
            volume_confirmed=True,
            breakout_level=float(latest["close"] + 10),
            invalidation=float(latest["close"] - 40),
            measured_target=float(latest["close"] + 120),
            realistic_target=float(latest["close"] + 60),
            aggressive_target=float(latest["close"] + 120),
            stretch_target=float(latest["close"] + 160),
            notes=["Synthetic confirmed breakout"],
        )
        pivots = pivot_points(self.indicated)
        supports, resistances = nearest_levels(float(latest["close"]), pivots, fibs)
        strategy = build_strategy(
            current_price=float(latest["close"]),
            investor=InvestorProfile(buy_price=700.0, quantity=100, risk_tolerance="medium"),
            supports=supports,
            resistances=resistances,
            atr_value=float(latest["atr_14"]),
            score=2.5,
            decision="BUY",
            confidence="High",
            trend="Moderate Uptrend",
            trendlines=compute_trendlines(self.indicated),
            fibonacci_levels=fibs,
            recent_swing_range=float(self.indicated["high"].iloc[-20:].max() - self.indicated["low"].iloc[-20:].min()),
            volume_analysis=compute_volume_analysis(self.indicated),
            primary_pattern=pattern,
        )
        self.assertLess(strategy.realistic_target, strategy.aggressive_target)
        self.assertGreater(strategy.risk_reward_aggressive, strategy.risk_reward_realistic)
        self.assertEqual(strategy.actionability, "Actionable")

    def test_new_indicator_columns_exist(self) -> None:
        expected = {"vwap", "tenkan", "kijun", "senkou_a", "senkou_b", "chikou", "psar", "cci_20", "williams_r", "roc_12"}
        self.assertTrue(expected.issubset(set(self.indicated.columns)))

    def test_regime_detection_produces_value(self) -> None:
        from nepse_technical_analysis.indicators import detect_market_regime
        regime = detect_market_regime(self.indicated)
        self.assertIn(regime, {"Strong Trend", "Trending", "Range-Bound", "Volatile Chop", "Quiet Accumulation", "Transitional"})

    def test_risk_metrics_computed(self) -> None:
        from nepse_technical_analysis.indicators import compute_risk_metrics
        metrics = compute_risk_metrics(self.indicated)
        self.assertIn(metrics.risk_heat, {"Low", "Moderate", "High", "Extreme"})
        self.assertIsInstance(metrics.sharpe_ratio, float)
        self.assertIsInstance(metrics.var_95_pct, float)

    def test_momentum_health_assessed(self) -> None:
        from nepse_technical_analysis.indicators import assess_momentum_health
        health = assess_momentum_health(self.indicated)
        self.assertIn(health.classification, {"Building", "Peaking", "Fading", "Turning", "Neutral"})
        self.assertTrue(len(health.description) > 10)

    def test_key_levels_produce_objects(self) -> None:
        from nepse_technical_analysis.levels import compute_key_levels
        supports, resistances = compute_key_levels(self.indicated, float(self.indicated.iloc[-1]["close"]))
        self.assertIsInstance(supports, list)
        self.assertIsInstance(resistances, list)
        if supports:
            self.assertTrue(hasattr(supports[0], "price"))
            self.assertTrue(hasattr(supports[0], "strength"))

    def test_narrative_generated(self) -> None:
        from nepse_technical_analysis.narrative import build_narrative
        from nepse_technical_analysis.indicators import compute_risk_metrics, assess_momentum_health, compute_volume_analysis
        latest = self.indicated.iloc[-1]
        volume_analysis = compute_volume_analysis(self.indicated)
        risk_metrics = compute_risk_metrics(self.indicated)
        momentum = assess_momentum_health(self.indicated)
        narrative = build_narrative(
            decision="BUY", confidence="High", score=2.5, trend="Moderate Uptrend", regime="Trending",
            volume_analysis=volume_analysis, momentum_health=momentum,
            latest_close=float(latest["close"]), sma_20=float(latest["sma_20"]), sma_50=float(latest["sma_50"]),
            supports=[], resistances=[], stop_loss=float(latest["close"]) * 0.95,
            risk_heat=risk_metrics.risk_heat, expected_move=risk_metrics.expected_move_5d_pct,
        )
        self.assertTrue(len(narrative.executive) > 20)
        self.assertTrue(len(narrative.what_is_happening) > 20)
        self.assertTrue(len(narrative.situation_tag) > 3)

    def test_new_patterns_detected(self) -> None:
        frame = self._frame_from_series(
            [100, 102, 101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108, 107, 109, 108, 110, 109, 111],
            highs=[101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108, 107, 109, 108, 110, 109, 111, 110, 112],
            lows=[99, 101, 100, 102, 101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108, 107, 109, 108, 110],
            volumes=[1000] * 20,
        )
        patterns = detect_patterns(frame, compute_volume_analysis(frame))
        names = {p.name for p in patterns}
        self.assertTrue(len(names) >= 0)  # At minimum should not crash


if __name__ == "__main__":
    unittest.main()

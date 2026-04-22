from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .models import ForecastBand, ForecastHorizon, PatternSignal


def _move_pct(current: float, target: float) -> float:
    return ((target / current) - 1.0) * 100 if current else 0.0


def _confidence_label(signal_strength: float, volatility_pct: float) -> str:
    if signal_strength >= 5 and volatility_pct <= 30:
        return "High"
    if signal_strength >= 2:
        return "Medium"
    return "Low"


def _softmax(weights: List[float]) -> List[float]:
    array = np.array(weights, dtype=float)
    stabilized = np.exp(array - np.max(array))
    output = stabilized / stabilized.sum()
    return [float(value * 100.0) for value in output]


def build_forecasts(
    frame,
    current_price: float,
    buy_price: float,
    score: float,
    trend: str,
    volume_analysis: Dict[str, float | str | bool],
    primary_pattern: Optional[PatternSignal] = None,
    regime: str = "Transitional",
) -> List[ForecastHorizon]:
    forecasts: List[ForecastHorizon] = []
    recent = frame.tail(90).copy()
    recent_returns = recent["returns"].dropna()
    daily_mean = float(recent_returns.mean()) if not recent_returns.empty else 0.0
    daily_std = float(recent_returns.std(ddof=0)) if len(recent_returns) > 1 else 0.015
    downside_tail = float(recent_returns.quantile(0.2)) if not recent_returns.empty else -daily_std
    upside_tail = float(recent_returns.quantile(0.8)) if not recent_returns.empty else daily_std
    persistence = float((np.sign(recent_returns).diff().fillna(0) == 0).mean()) if not recent_returns.empty else 0.5
    trend_bias = max(-1.0, min(1.0, score / 4.0))
    relative_volume = float(volume_analysis["relative_volume"])
    volume_bonus = 0.15 if bool(volume_analysis["volume_confirmation"]) else -0.08 if relative_volume < 1.0 else 0.0
    volatility_pct = daily_std * np.sqrt(252) * 100.0

    # Regime adjustment
    regime_drift_bonus = {
        "Strong Trend": 0.15,
        "Trending": 0.08,
        "Range-Bound": 0.0,
        "Volatile Chop": -0.05,
        "Quiet Accumulation": 0.05,
        "Transitional": 0.0,
    }.get(regime, 0.0)

    for name, days in (("1 Week", 5), ("1 Month", 22), ("3 Months", 66)):
        scale = np.sqrt(days)
        drift = daily_mean * days + trend_bias * daily_std * scale * 0.45 + volume_bonus + regime_drift_bonus * days * 0.01
        lower_return = downside_tail * scale + min(0.0, drift * 0.6) - daily_std * scale * 0.15
        upper_return = upside_tail * scale + max(0.0, drift * 0.6) + daily_std * scale * 0.15
        base_return = drift

        bearish_price = max(current_price * (1.0 + lower_return), current_price * 0.45)
        base_price = max(current_price * (1.0 + base_return), current_price * 0.5)
        bullish_price = max(current_price * (1.0 + upper_return), base_price + current_price * 0.01)
        if primary_pattern is not None and primary_pattern.state in {"forming", "confirmed"}:
            if primary_pattern.bias == "bullish":
                if primary_pattern.realistic_target is not None:
                    base_price = max(base_price, float(primary_pattern.realistic_target) if days > 5 else (current_price + (float(primary_pattern.realistic_target) - current_price) * 0.65))
                if primary_pattern.aggressive_target is not None:
                    bullish_price = max(bullish_price, float(primary_pattern.aggressive_target) if days > 5 else (current_price + (float(primary_pattern.aggressive_target) - current_price) * 0.7))
                if primary_pattern.invalidation is not None:
                    bearish_price = min(bearish_price, float(primary_pattern.invalidation))
            elif primary_pattern.bias == "bearish":
                if primary_pattern.realistic_target is not None:
                    base_price = min(base_price, float(primary_pattern.realistic_target) if days > 5 else (current_price + (float(primary_pattern.realistic_target) - current_price) * 0.65))
                if primary_pattern.aggressive_target is not None:
                    bearish_price = min(bearish_price, float(primary_pattern.aggressive_target) if days > 5 else (current_price + (float(primary_pattern.aggressive_target) - current_price) * 0.7))
                if primary_pattern.invalidation is not None:
                    bullish_price = max(bullish_price, float(primary_pattern.invalidation))
        if bearish_price >= base_price:
            bearish_price = base_price * 0.97
        if base_price >= bullish_price:
            bullish_price = base_price * 1.03

        alignment = trend_bias + (0.35 if bool(volume_analysis["volume_confirmation"]) else -0.2 if relative_volume < 1.0 else 0.0)
        probabilities = _softmax(
            [
                -alignment + (0.2 if str(volume_analysis["accumulation_distribution_bias"]) == "Distribution" else 0.0),
                0.35 - abs(alignment) * 0.25 + (0.1 if 0.35 <= persistence <= 0.65 else -0.05),
                alignment + (0.2 if str(volume_analysis["accumulation_distribution_bias"]) == "Accumulation" else 0.0),
            ]
        )
        bear_probability, base_probability, bull_probability = probabilities

        confidence = _confidence_label(abs(score), volatility_pct)
        if primary_pattern is not None:
            if primary_pattern.state == "confirmed" and primary_pattern.volume_confirmed and confidence == "Medium":
                confidence = "High"
            elif primary_pattern.state == "forming" and confidence == "High":
                confidence = "Medium"
        if not bool(volume_analysis["volume_confirmation"]) and confidence == "High":
            confidence = "Medium"
        elif relative_volume < 0.9 and confidence == "Medium":
            confidence = "Low"

        drivers = [
            f"Recent daily drift {daily_mean * 100:.2f}% with realized volatility {daily_std * 100:.2f}%",
            f"Trend persistence {persistence * 100:.1f}% across recent sessions",
            f"Volume state: {volume_analysis['volume_trend']} with relative volume {relative_volume:.2f}x",
        ]
        if primary_pattern is not None:
            drivers.append(f"Primary pattern: {primary_pattern.name} ({primary_pattern.state}, {primary_pattern.bias})")

        narrative = (
            f"{trend} setup in a {regime.lower()} regime with return-distribution projection over {days} sessions. "
            f"Confidence is adjusted for participation and follow-through quality."
        )

        forecasts.append(
            ForecastHorizon(
                name=name,
                days=days,
                bearish=ForecastBand(
                    label="Bearish",
                    price=round(bearish_price, 2),
                    move_from_current_pct=round(_move_pct(current_price, bearish_price), 2),
                    move_from_entry_pct=round(_move_pct(buy_price, bearish_price), 2),
                    probability_pct=round(bear_probability, 2),
                ),
                base=ForecastBand(
                    label="Base",
                    price=round(base_price, 2),
                    move_from_current_pct=round(_move_pct(current_price, base_price), 2),
                    move_from_entry_pct=round(_move_pct(buy_price, base_price), 2),
                    probability_pct=round(base_probability, 2),
                ),
                bullish=ForecastBand(
                    label="Bullish",
                    price=round(bullish_price, 2),
                    move_from_current_pct=round(_move_pct(current_price, bullish_price), 2),
                    move_from_entry_pct=round(_move_pct(buy_price, bullish_price), 2),
                    probability_pct=round(bull_probability, 2),
                ),
                confidence=confidence,
                narrative=narrative,
                drivers=drivers,
            )
        )
    return forecasts

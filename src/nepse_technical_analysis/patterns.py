from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .models import PatternSignal


def _clip(value: float, minimum: float, maximum: float) -> float:
    return float(max(minimum, min(maximum, value)))


def _find_swings(frame: pd.DataFrame, window: int = 2) -> Tuple[List[int], List[int]]:
    highs: List[int] = []
    lows: List[int] = []
    for idx in range(window, len(frame) - window):
        high_slice = frame["high"].iloc[idx - window:idx + window + 1]
        low_slice = frame["low"].iloc[idx - window:idx + window + 1]
        if frame["high"].iloc[idx] == high_slice.max():
            highs.append(idx)
        if frame["low"].iloc[idx] == low_slice.min():
            lows.append(idx)
    return highs, lows


def _line_value(start_idx: int, start_value: float, end_idx: int, end_value: float, target_idx: int) -> float:
    if end_idx == start_idx:
        return float(end_value)
    slope = (end_value - start_value) / (end_idx - start_idx)
    return float(start_value + slope * (target_idx - start_idx))


def _build_pattern(
    name: str,
    category: str,
    bias: str,
    state: str,
    strength: float,
    reliability_tier: str,
    volume_confirmed: bool,
    breakout_level: Optional[float],
    invalidation: Optional[float],
    measured_target: Optional[float],
    realistic_target: Optional[float],
    aggressive_target: Optional[float],
    stretch_target: Optional[float],
    notes: List[str],
    start_index: Optional[int] = None,
    end_index: Optional[int] = None,
) -> PatternSignal:
    return PatternSignal(
        name=name,
        category=category,
        bias=bias,
        state=state,
        strength=round(strength, 3),
        reliability_tier=reliability_tier,
        volume_confirmed=volume_confirmed,
        breakout_level=round(breakout_level, 2) if breakout_level is not None else None,
        invalidation=round(invalidation, 2) if invalidation is not None else None,
        measured_target=round(measured_target, 2) if measured_target is not None else None,
        realistic_target=round(realistic_target, 2) if realistic_target is not None else None,
        aggressive_target=round(aggressive_target, 2) if aggressive_target is not None else None,
        stretch_target=round(stretch_target, 2) if stretch_target is not None else None,
        notes=notes,
        start_index=start_index,
        end_index=end_index,
    )


def _global_position(frame: pd.DataFrame, sub_length: int, local_index: int) -> int:
    start = max(len(frame) - sub_length, 0)
    position = min(max(start + local_index, 0), len(frame) - 1)
    return int(frame.index[position])


# ----------------------------- CANDLESTICK PATTERNS ----------------------------- #


def _candlestick_patterns(frame: pd.DataFrame) -> List[PatternSignal]:
    patterns: List[PatternSignal] = []
    if len(frame) < 5:
        return patterns
    recent = frame.iloc[-5:].copy()
    last = recent.iloc[-1]
    prev = recent.iloc[-2]
    third = recent.iloc[-3]

    body = abs(last["close"] - last["open"])
    candle_range = max(last["high"] - last["low"], 1e-6)
    upper_shadow = last["high"] - max(last["open"], last["close"])
    lower_shadow = min(last["open"], last["close"]) - last["low"]
    prior_trend_down = recent["close"].iloc[0] > recent["close"].iloc[-2]
    prior_trend_up = recent["close"].iloc[0] < recent["close"].iloc[-2]

    if lower_shadow > body * 2.0 and upper_shadow <= body * 0.75 and prior_trend_down:
        patterns.append(
            _build_pattern(
                "Hammer", "candlestick", "bullish", "confirmed", 0.9, "Medium", False,
                breakout_level=float(last["high"]), invalidation=float(last["low"]),
                measured_target=float(last["close"] + candle_range),
                realistic_target=float(last["close"] + candle_range * 0.6),
                aggressive_target=float(last["close"] + candle_range),
                stretch_target=float(last["close"] + candle_range * 1.4),
                notes=["Long lower wick after a short-term decline"],
                start_index=int(recent.index[-1]), end_index=int(recent.index[-1]),
            )
        )

    if upper_shadow > body * 2.0 and lower_shadow <= body * 0.75 and prior_trend_up:
        patterns.append(
            _build_pattern(
                "Shooting Star", "candlestick", "bearish", "confirmed", 0.9, "Medium", False,
                breakout_level=float(last["low"]), invalidation=float(last["high"]),
                measured_target=float(last["close"] - candle_range),
                realistic_target=float(last["close"] - candle_range * 0.6),
                aggressive_target=float(last["close"] - candle_range),
                stretch_target=float(last["close"] - candle_range * 1.4),
                notes=["Long upper wick after a short-term rise"],
                start_index=int(recent.index[-1]), end_index=int(recent.index[-1]),
            )
        )

    prev_bearish = prev["close"] < prev["open"]
    prev_bullish = prev["close"] > prev["open"]
    last_bullish = last["close"] > last["open"]
    last_bearish = last["close"] < last["open"]

    if prev_bearish and last_bullish and last["close"] >= prev["open"] and last["open"] <= prev["close"]:
        patterns.append(
            _build_pattern(
                "Bullish Engulfing", "candlestick", "bullish", "confirmed", 1.0, "Medium", False,
                breakout_level=float(last["high"]), invalidation=float(min(prev["low"], last["low"])),
                measured_target=float(last["close"] + candle_range * 1.2),
                realistic_target=float(last["close"] + candle_range * 0.7),
                aggressive_target=float(last["close"] + candle_range * 1.2),
                stretch_target=None,
                notes=["Bullish candle fully engulfs previous bearish body"],
                start_index=int(recent.index[-2]), end_index=int(recent.index[-1]),
            )
        )
    if prev_bullish and last_bearish and last["open"] >= prev["close"] and last["close"] <= prev["open"]:
        patterns.append(
            _build_pattern(
                "Bearish Engulfing", "candlestick", "bearish", "confirmed", 1.0, "Medium", False,
                breakout_level=float(last["low"]), invalidation=float(max(prev["high"], last["high"])),
                measured_target=float(last["close"] - candle_range * 1.2),
                realistic_target=float(last["close"] - candle_range * 0.7),
                aggressive_target=float(last["close"] - candle_range * 1.2),
                stretch_target=None,
                notes=["Bearish candle fully engulfs previous bullish body"],
                start_index=int(recent.index[-2]), end_index=int(recent.index[-1]),
            )
        )

    # Harami patterns
    if prev_bearish and body < abs(prev["close"] - prev["open"]) * 0.6 and last["close"] > prev["close"] and last["open"] < prev["open"]:
        patterns.append(
            _build_pattern(
                "Bullish Harami", "candlestick", "bullish", "forming", 0.7, "Medium", False,
                breakout_level=float(last["high"]), invalidation=float(prev["low"]),
                measured_target=float(last["close"] + candle_range * 1.5),
                realistic_target=float(last["close"] + candle_range * 0.8),
                aggressive_target=float(last["close"] + candle_range * 1.5),
                stretch_target=None,
                notes=["Small bullish body inside previous large bearish body — potential reversal"],
                start_index=int(recent.index[-2]), end_index=int(recent.index[-1]),
            )
        )
    if prev_bullish and body < abs(prev["close"] - prev["open"]) * 0.6 and last["close"] < prev["close"] and last["open"] > prev["open"]:
        patterns.append(
            _build_pattern(
                "Bearish Harami", "candlestick", "bearish", "forming", 0.7, "Medium", False,
                breakout_level=float(last["low"]), invalidation=float(prev["high"]),
                measured_target=float(last["close"] - candle_range * 1.5),
                realistic_target=float(last["close"] - candle_range * 0.8),
                aggressive_target=float(last["close"] - candle_range * 1.5),
                stretch_target=None,
                notes=["Small bearish body inside previous large bullish body — potential reversal"],
                start_index=int(recent.index[-2]), end_index=int(recent.index[-1]),
            )
        )

    doji_ratio = body / candle_range
    if doji_ratio <= 0.1:
        patterns.append(
            _build_pattern(
                "Doji", "candlestick", "neutral", "forming", 0.4, "Low", False,
                breakout_level=None, invalidation=None, measured_target=None,
                realistic_target=None, aggressive_target=None, stretch_target=None,
                notes=["Indecision candle; requires confirmation from the next sessions"],
                start_index=int(recent.index[-1]), end_index=int(recent.index[-1]),
            )
        )

    if third["close"] < third["open"] and prev_bearish and last_bullish and last["close"] > (third["open"] + third["close"]) / 2:
        patterns.append(
            _build_pattern(
                "Morning Star", "candlestick", "bullish", "forming", 0.8, "Medium", False,
                breakout_level=float(last["high"]), invalidation=float(min(third["low"], prev["low"], last["low"])),
                measured_target=float(last["close"] + candle_range * 1.6),
                realistic_target=float(last["close"] + candle_range),
                aggressive_target=float(last["close"] + candle_range * 1.6),
                stretch_target=None,
                notes=["Three-candle bullish reversal pattern"],
                start_index=int(recent.index[-3]), end_index=int(recent.index[-1]),
            )
        )
    if third["close"] > third["open"] and prev_bullish and last_bearish and last["close"] < (third["open"] + third["close"]) / 2:
        patterns.append(
            _build_pattern(
                "Evening Star", "candlestick", "bearish", "forming", 0.8, "Medium", False,
                breakout_level=float(last["low"]), invalidation=float(max(third["high"], prev["high"], last["high"])),
                measured_target=float(last["close"] - candle_range * 1.6),
                realistic_target=float(last["close"] - candle_range),
                aggressive_target=float(last["close"] - candle_range * 1.6),
                stretch_target=None,
                notes=["Three-candle bearish reversal pattern"],
                start_index=int(recent.index[-3]), end_index=int(recent.index[-1]),
            )
        )
    return patterns


# ----------------------------- CHART PATTERNS ----------------------------- #


def _detect_double_bottom(frame: pd.DataFrame, volume_confirmed: bool) -> Optional[PatternSignal]:
    sub = frame.tail(80).reset_index(drop=True)
    highs, lows = _find_swings(sub, 2)
    low1 = low2 = None
    if len(lows) >= 2:
        candidate1, candidate2 = lows[-2], lows[-1]
        if candidate2 - candidate1 >= 4:
            low1, low2 = candidate1, candidate2
    if low1 is None or low2 is None:
        first_half = sub.iloc[:len(sub) // 2]
        second_half = sub.iloc[len(sub) // 2:]
        if first_half.empty or second_half.empty:
            return None
        low1 = int(first_half["low"].idxmin())
        low2 = int(second_half["low"].idxmin())
    val1 = float(sub["low"].iloc[low1])
    val2 = float(sub["low"].iloc[low2])
    if abs(val1 - val2) / max(min(val1, val2), 1.0) > 0.05:
        return None
    neckline = float(sub["high"].iloc[low1:low2 + 1].max())
    last_close = float(sub["close"].iloc[-1])
    state = "confirmed" if last_close >= neckline * 0.985 else "forming"
    base_low = min(val1, val2)
    move = neckline - base_low
    return _build_pattern(
        "Double Bottom", "chart", "bullish", state, 1.2 if state == "confirmed" else 0.8,
        "High" if state == "confirmed" else "Medium", volume_confirmed,
        breakout_level=neckline, invalidation=base_low * 0.98,
        measured_target=neckline + move, realistic_target=neckline + move * 0.6,
        aggressive_target=neckline + move,
        stretch_target=neckline + move * 1.25 if volume_confirmed and state == "confirmed" else None,
        notes=["Two comparable swing lows with a neckline breakout requirement"],
        start_index=_global_position(frame, len(sub), low1),
        end_index=_global_position(frame, len(sub), len(sub) - 1),
    )


def _detect_double_top(frame: pd.DataFrame, volume_confirmed: bool) -> Optional[PatternSignal]:
    sub = frame.tail(80).reset_index(drop=True)
    highs, lows = _find_swings(sub, 2)
    if len(highs) < 2:
        return None
    high1, high2 = highs[-2], highs[-1]
    if high2 - high1 < 4:
        return None
    val1 = float(sub["high"].iloc[high1])
    val2 = float(sub["high"].iloc[high2])
    if abs(val1 - val2) / max(min(val1, val2), 1.0) > 0.05:
        return None
    neckline = float(sub["low"].iloc[high1:high2 + 1].min())
    last_close = float(sub["close"].iloc[-1])
    state = "confirmed" if last_close <= neckline * 1.015 else "forming"
    move = max(val1, val2) - neckline
    return _build_pattern(
        "Double Top", "chart", "bearish", state, 1.2 if state == "confirmed" else 0.8,
        "High" if state == "confirmed" else "Medium", volume_confirmed,
        breakout_level=neckline, invalidation=max(val1, val2) * 1.02,
        measured_target=neckline - move, realistic_target=neckline - move * 0.6,
        aggressive_target=neckline - move,
        stretch_target=neckline - move * 1.25 if volume_confirmed and state == "confirmed" else None,
        notes=["Two comparable swing highs with neckline support underneath"],
        start_index=_global_position(frame, len(sub), high1),
        end_index=_global_position(frame, len(sub), len(sub) - 1),
    )


def _detect_head_shoulders(frame: pd.DataFrame, inverse: bool, volume_confirmed: bool) -> Optional[PatternSignal]:
    sub = frame.tail(90).reset_index(drop=True)
    highs, lows = _find_swings(sub, 2)
    left_zone = sub.iloc[:len(sub) // 3]
    middle_zone = sub.iloc[len(sub) // 3:2 * len(sub) // 3]
    right_zone = sub.iloc[2 * len(sub) // 3:]
    if inverse:
        points = lows[-3:] if len(lows) >= 3 else []
        if len(points) < 3 and not (left_zone.empty or middle_zone.empty or right_zone.empty):
            points = [int(left_zone["low"].idxmin()), int(middle_zone["low"].idxmin()), int(right_zone["low"].idxmin())]
        if len(points) < 3:
            return None
        left, head, right = points
        left_val, head_val, right_val = float(sub["low"].iloc[left]), float(sub["low"].iloc[head]), float(sub["low"].iloc[right])
        if not (head_val < left_val and head_val < right_val) or abs(left_val - right_val) / max(min(left_val, right_val), 1.0) > 0.08:
            if left_zone.empty or middle_zone.empty or right_zone.empty:
                return None
            left, head, right = int(left_zone["low"].idxmin()), int(middle_zone["low"].idxmin()), int(right_zone["low"].idxmin())
            left_val, head_val, right_val = float(sub["low"].iloc[left]), float(sub["low"].iloc[head]), float(sub["low"].iloc[right])
            if not (head_val < left_val and head_val < right_val):
                return None
        t1 = float(sub["high"].iloc[left:head + 1].max())
        t2 = float(sub["high"].iloc[head:right + 1].max())
        neckline = (t1 + t2) / 2
        last_close = float(sub["close"].iloc[-1])
        state = "confirmed" if last_close >= neckline * 0.985 else "forming"
        move = neckline - head_val
        return _build_pattern(
            "Inverse Head and Shoulders", "chart", "bullish", state, 1.4 if state == "confirmed" else 0.9,
            "High", volume_confirmed, breakout_level=neckline, invalidation=head_val * 0.98,
            measured_target=neckline + move, realistic_target=neckline + move * 0.65,
            aggressive_target=neckline + move,
            stretch_target=neckline + move * 1.25 if volume_confirmed and state == "confirmed" else None,
            notes=["Three-trough reversal with middle trough materially lower than shoulders"],
            start_index=_global_position(frame, len(sub), left),
            end_index=_global_position(frame, len(sub), len(sub) - 1),
        )
    points = highs[-3:] if len(highs) >= 3 else []
    if len(points) < 3 and not (left_zone.empty or middle_zone.empty or right_zone.empty):
        points = [int(left_zone["high"].idxmax()), int(middle_zone["high"].idxmax()), int(right_zone["high"].idxmax())]
    if len(points) < 3:
        return None
    left, head, right = points
    left_val, head_val, right_val = float(sub["high"].iloc[left]), float(sub["high"].iloc[head]), float(sub["high"].iloc[right])
    if not (head_val > left_val and head_val > right_val) or abs(left_val - right_val) / max(min(left_val, right_val), 1.0) > 0.08:
        if left_zone.empty or middle_zone.empty or right_zone.empty:
            return None
        left, head, right = int(left_zone["high"].idxmax()), int(middle_zone["high"].idxmax()), int(right_zone["high"].idxmax())
        left_val, head_val, right_val = float(sub["high"].iloc[left]), float(sub["high"].iloc[head]), float(sub["high"].iloc[right])
        if not (head_val > left_val and head_val > right_val):
            return None
    t1 = float(sub["low"].iloc[left:head + 1].min())
    t2 = float(sub["low"].iloc[head:right + 1].min())
    neckline = (t1 + t2) / 2
    last_close = float(sub["close"].iloc[-1])
    state = "confirmed" if last_close <= neckline * 1.015 else "forming"
    move = head_val - neckline
    return _build_pattern(
        "Head and Shoulders", "chart", "bearish", state, 1.4 if state == "confirmed" else 0.9,
        "High", volume_confirmed, breakout_level=neckline, invalidation=head_val * 1.02,
        measured_target=neckline - move, realistic_target=neckline - move * 0.65,
        aggressive_target=neckline - move,
        stretch_target=neckline - move * 1.25 if volume_confirmed and state == "confirmed" else None,
        notes=["Three-peak reversal with central head above both shoulders"],
        start_index=_global_position(frame, len(sub), left),
        end_index=_global_position(frame, len(sub), len(sub) - 1),
    )


def _detect_triangle(frame: pd.DataFrame, volume_confirmed: bool) -> List[PatternSignal]:
    patterns: List[PatternSignal] = []
    sub = frame.tail(35).reset_index(drop=True)
    if len(sub) < 20:
        return patterns
    x = np.arange(len(sub), dtype=float)
    high_slope, high_intercept = np.polyfit(x, sub["high"].to_numpy(dtype=float), 1)
    low_slope, low_intercept = np.polyfit(x, sub["low"].to_numpy(dtype=float), 1)
    start_high = high_intercept
    end_high = high_slope * (len(sub) - 1) + high_intercept
    start_low = low_intercept
    end_low = low_slope * (len(sub) - 1) + low_intercept
    range_start = start_high - start_low
    range_end = end_high - end_low
    if range_end <= 0 or range_start <= 0:
        return patterns
    converging = range_end < range_start * 0.8
    last_close = float(sub["close"].iloc[-1])
    top_line = float(end_high)
    bottom_line = float(end_low)
    width = range_start

    recent_high_range = (float(sub["high"].tail(12).max()) - float(sub["high"].tail(12).min())) / max(float(sub["close"].iloc[-1]), 1.0)
    if ((converging and abs(high_slope) < abs(low_slope) * 0.45 and low_slope > 0) or (recent_high_range < 0.03 and low_slope > 0)):
        state = "confirmed" if last_close >= top_line * 0.99 else "forming"
        patterns.append(
            _build_pattern(
                "Ascending Triangle", "chart", "bullish", state, 1.1 if state == "confirmed" else 0.75,
                "Medium", volume_confirmed, breakout_level=top_line, invalidation=bottom_line * 0.99,
                measured_target=top_line + width, realistic_target=top_line + width * 0.55,
                aggressive_target=top_line + width,
                stretch_target=top_line + width * 1.2 if volume_confirmed and state == "confirmed" else None,
                notes=["Flat resistance with rising support"],
                start_index=_global_position(frame, len(sub), 0),
                end_index=_global_position(frame, len(sub), len(sub) - 1),
            )
        )
    elif converging and abs(low_slope) < abs(high_slope) * 0.45 and high_slope < 0:
        state = "confirmed" if last_close <= bottom_line * 1.01 else "forming"
        patterns.append(
            _build_pattern(
                "Descending Triangle", "chart", "bearish", state, 1.1 if state == "confirmed" else 0.75,
                "Medium", volume_confirmed, breakout_level=bottom_line, invalidation=top_line * 1.01,
                measured_target=bottom_line - width, realistic_target=bottom_line - width * 0.55,
                aggressive_target=bottom_line - width,
                stretch_target=bottom_line - width * 1.2 if volume_confirmed and state == "confirmed" else None,
                notes=["Flat support with falling resistance"],
                start_index=_global_position(frame, len(sub), 0),
                end_index=_global_position(frame, len(sub), len(sub) - 1),
            )
        )
    elif converging and high_slope < 0 and low_slope > 0:
        bull_bias = last_close > (top_line + bottom_line) / 2
        patterns.append(
            _build_pattern(
                "Symmetrical Triangle", "chart", "bullish" if bull_bias else "bearish", "forming", 0.7,
                "Medium", volume_confirmed,
                breakout_level=top_line if bull_bias else bottom_line,
                invalidation=bottom_line * 0.99 if bull_bias else top_line * 1.01,
                measured_target=(top_line + width) if bull_bias else (bottom_line - width),
                realistic_target=(top_line + width * 0.5) if bull_bias else (bottom_line - width * 0.5),
                aggressive_target=(top_line + width) if bull_bias else (bottom_line - width),
                stretch_target=None,
                notes=["Converging high and low trendlines without directional breakout yet"],
                start_index=_global_position(frame, len(sub), 0),
                end_index=_global_position(frame, len(sub), len(sub) - 1),
            )
        )
    return patterns


def _detect_wedge(frame: pd.DataFrame, volume_confirmed: bool) -> List[PatternSignal]:
    patterns: List[PatternSignal] = []
    sub = frame.tail(30).reset_index(drop=True)
    x = np.arange(len(sub), dtype=float)
    high_slope, high_intercept = np.polyfit(x, sub["high"].to_numpy(dtype=float), 1)
    low_slope, low_intercept = np.polyfit(x, sub["low"].to_numpy(dtype=float), 1)
    start_spread = high_intercept - low_intercept
    end_spread = (high_slope * (len(sub) - 1) + high_intercept) - (low_slope * (len(sub) - 1) + low_intercept)
    converging = end_spread < start_spread * 0.8
    if not converging:
        return patterns
    recent_high_range = (float(sub["high"].tail(10).max()) - float(sub["high"].tail(10).min())) / max(float(sub["close"].iloc[-1]), 1.0)
    recent_low_range = (float(sub["low"].tail(10).max()) - float(sub["low"].tail(10).min())) / max(float(sub["close"].iloc[-1]), 1.0)
    width = max(start_spread, 1.0)
    last_close = float(sub["close"].iloc[-1])
    top_line = float(high_slope * (len(sub) - 1) + high_intercept)
    bottom_line = float(low_slope * (len(sub) - 1) + low_intercept)
    if high_slope < 0 and low_slope < 0 and recent_low_range > 0.015:
        state = "confirmed" if last_close >= top_line * 0.99 else "forming"
        patterns.append(
            _build_pattern(
                "Falling Wedge", "chart", "bullish", state, 1.0 if state == "confirmed" else 0.7,
                "Medium", volume_confirmed, breakout_level=top_line, invalidation=bottom_line * 0.99,
                measured_target=top_line + width, realistic_target=top_line + width * 0.55,
                aggressive_target=top_line + width, stretch_target=None,
                notes=["Converging downward channel with bullish breakout potential"],
                start_index=_global_position(frame, len(sub), 0),
                end_index=_global_position(frame, len(sub), len(sub) - 1),
            )
        )
    elif high_slope > 0 and low_slope > 0 and recent_high_range > 0.03:
        state = "confirmed" if last_close <= bottom_line * 1.01 else "forming"
        patterns.append(
            _build_pattern(
                "Rising Wedge", "chart", "bearish", state, 1.0 if state == "confirmed" else 0.7,
                "Medium", volume_confirmed, breakout_level=bottom_line, invalidation=top_line * 1.01,
                measured_target=bottom_line - width, realistic_target=bottom_line - width * 0.55,
                aggressive_target=bottom_line - width, stretch_target=None,
                notes=["Converging upward channel with bearish breakdown risk"],
                start_index=_global_position(frame, len(sub), 0),
                end_index=_global_position(frame, len(sub), len(sub) - 1),
            )
        )
    return patterns


def _detect_flag(frame: pd.DataFrame, volume_confirmed: bool) -> List[PatternSignal]:
    patterns: List[PatternSignal] = []
    if len(frame) < 25:
        return patterns
    sub = frame.tail(25).reset_index(drop=True)
    impulse = float(sub["close"].iloc[12] - sub["close"].iloc[0])
    consolidation = sub.iloc[12:]
    slope = np.polyfit(np.arange(len(consolidation)), consolidation["close"].to_numpy(dtype=float), 1)[0]
    width = float(consolidation["high"].max() - consolidation["low"].min())
    if impulse > width * 1.2 and slope <= 0:
        breakout = float(consolidation["high"].max())
        state = "confirmed" if float(sub["close"].iloc[-1]) >= breakout * 0.99 else "forming"
        patterns.append(
            _build_pattern(
                "Bull Flag", "chart", "bullish", state, 0.9 if state == "confirmed" else 0.65,
                "Medium", volume_confirmed, breakout_level=breakout,
                invalidation=float(consolidation["low"].min()) * 0.99,
                measured_target=breakout + impulse, realistic_target=breakout + impulse * 0.55,
                aggressive_target=breakout + impulse, stretch_target=None,
                notes=["Strong impulse followed by a controlled downward drift"],
                start_index=_global_position(frame, len(sub), 0),
                end_index=_global_position(frame, len(sub), len(sub) - 1),
            )
        )
    if impulse < -width * 1.2 and slope >= 0:
        breakout = float(consolidation["low"].min())
        state = "confirmed" if float(sub["close"].iloc[-1]) <= breakout * 1.01 else "forming"
        patterns.append(
            _build_pattern(
                "Bear Flag", "chart", "bearish", state, 0.9 if state == "confirmed" else 0.65,
                "Medium", volume_confirmed, breakout_level=breakout,
                invalidation=float(consolidation["high"].max()) * 1.01,
                measured_target=breakout + impulse, realistic_target=breakout + impulse * 0.55,
                aggressive_target=breakout + impulse, stretch_target=None,
                notes=["Strong decline followed by a controlled upward drift"],
                start_index=_global_position(frame, len(sub), 0),
                end_index=_global_position(frame, len(sub), len(sub) - 1),
            )
        )
    return patterns


def _detect_cup_handle(frame: pd.DataFrame, volume_confirmed: bool) -> Optional[PatternSignal]:
    if len(frame) < 40:
        return None
    sub = frame.tail(min(70, len(frame))).reset_index(drop=True)
    first_third = sub.iloc[:max(12, len(sub) // 4)]
    middle = sub.iloc[max(12, len(sub) // 4):max(24, (len(sub) * 3) // 4)]
    last_third = sub.iloc[max(24, (len(sub) * 3) // 4):]
    left_rim_idx = int(first_third["high"].idxmax())
    trough_idx = int(middle["low"].idxmin())
    right_rim_idx = int(last_third["high"].idxmax())
    left_rim = float(sub["high"].iloc[left_rim_idx])
    trough = float(sub["low"].iloc[trough_idx])
    right_rim = float(sub["high"].iloc[right_rim_idx])
    if left_rim_idx >= trough_idx or trough_idx >= right_rim_idx:
        return None
    rim_similarity = abs(left_rim - right_rim) / max(min(left_rim, right_rim), 1.0)
    if rim_similarity > 0.08:
        return None
    depth = min(left_rim, right_rim) - trough
    if depth <= 0:
        return None
    handle = sub.iloc[right_rim_idx:]
    handle_low = float(handle["low"].min())
    handle_retrace = (right_rim - handle_low) / max(depth, 1.0)
    if handle_retrace > 0.55:
        return None
    breakout = max(left_rim, right_rim)
    last_close = float(sub["close"].iloc[-1])
    state = "confirmed" if last_close >= breakout * 0.99 else "forming"
    return _build_pattern(
        "Cup and Handle", "chart", "bullish", state, 1.3 if state == "confirmed" else 0.85,
        "High" if state == "confirmed" else "Medium", volume_confirmed,
        breakout_level=breakout, invalidation=handle_low * 0.99,
        measured_target=breakout + depth, realistic_target=breakout + depth * 0.6,
        aggressive_target=breakout + depth,
        stretch_target=breakout + depth * 1.25 if volume_confirmed and state == "confirmed" else None,
        notes=["Rounded base followed by a shallow handle retracement"],
        start_index=_global_position(frame, len(sub), left_rim_idx),
        end_index=_global_position(frame, len(sub), len(sub) - 1),
    )


def _detect_rectangle(frame: pd.DataFrame, volume_confirmed: bool) -> Optional[PatternSignal]:
    sub = frame.tail(40).reset_index(drop=True)
    if len(sub) < 25:
        return None
    x = np.arange(len(sub), dtype=float)
    high_slope, high_intercept = np.polyfit(x, sub["high"].to_numpy(dtype=float), 1)
    low_slope, low_intercept = np.polyfit(x, sub["low"].to_numpy(dtype=float), 1)
    # Flat lines
    if abs(high_slope) > 0.002 or abs(low_slope) > 0.002:
        return None
    top = float(sub["high"].quantile(0.85))
    bottom = float(sub["low"].quantile(0.15))
    width = top - bottom
    if width / bottom < 0.04:
        return None
    last_close = float(sub["close"].iloc[-1])
    mid = (top + bottom) / 2
    bias = "bullish" if last_close > mid else "bearish"
    state = "forming"
    if last_close >= top * 0.99:
        state = "confirmed"
    elif last_close <= bottom * 1.01:
        state = "confirmed"
    return _build_pattern(
        "Rectangle", "chart", bias, state, 0.8 if state == "confirmed" else 0.55,
        "Medium", volume_confirmed,
        breakout_level=top if bias == "bullish" else bottom,
        invalidation=bottom * 0.99 if bias == "bullish" else top * 1.01,
        measured_target=(top + width) if bias == "bullish" else (bottom - width),
        realistic_target=(top + width * 0.5) if bias == "bullish" else (bottom - width * 0.5),
        aggressive_target=(top + width) if bias == "bullish" else (bottom - width),
        stretch_target=None,
        notes=["Price oscillating between clear support and resistance boundaries"],
        start_index=_global_position(frame, len(sub), 0),
        end_index=_global_position(frame, len(sub), len(sub) - 1),
    )


def _detect_pennant(frame: pd.DataFrame, volume_confirmed: bool) -> Optional[PatternSignal]:
    if len(frame) < 30:
        return None
    sub = frame.tail(30).reset_index(drop=True)
    impulse = sub.iloc[:10]
    consolidation = sub.iloc[10:]
    if len(impulse) < 5 or len(consolidation) < 10:
        return None
    impulse_move = float(impulse["close"].iloc[-1] - impulse["close"].iloc[0])
    if abs(impulse_move) / max(float(impulse["close"].iloc[0]), 1.0) < 0.08:
        return None
    x = np.arange(len(consolidation), dtype=float)
    high_slope, high_intercept = np.polyfit(x, consolidation["high"].to_numpy(dtype=float), 1)
    low_slope, low_intercept = np.polyfit(x, consolidation["low"].to_numpy(dtype=float), 1)
    start_spread = high_intercept - low_intercept
    end_spread = (high_slope * (len(consolidation) - 1) + high_intercept) - (low_slope * (len(consolidation) - 1) + low_intercept)
    if end_spread >= start_spread * 0.65:
        return None
    last_close = float(sub["close"].iloc[-1])
    top_line = float(high_slope * (len(consolidation) - 1) + high_intercept)
    bottom_line = float(low_slope * (len(consolidation) - 1) + low_intercept)
    bias = "bullish" if impulse_move > 0 else "bearish"
    state = "confirmed" if (bias == "bullish" and last_close >= top_line * 0.99) or (bias == "bearish" and last_close <= bottom_line * 1.01) else "forming"
    target = float(consolidation["close"].iloc[-1] + impulse_move)
    return _build_pattern(
        "Pennant", "chart", bias, state, 1.0 if state == "confirmed" else 0.7,
        "Medium", volume_confirmed,
        breakout_level=top_line if bias == "bullish" else bottom_line,
        invalidation=bottom_line * 0.99 if bias == "bullish" else top_line * 1.01,
        measured_target=target, realistic_target=float(consolidation["close"].iloc[-1] + impulse_move * 0.6),
        aggressive_target=target, stretch_target=None,
        notes=["Sharp impulse followed by a tight symmetrical consolidation"],
        start_index=_global_position(frame, len(sub), 0),
        end_index=_global_position(frame, len(sub), len(sub) - 1),
    )


def _detect_triple_top_bottom(frame: pd.DataFrame, volume_confirmed: bool) -> List[PatternSignal]:
    patterns: List[PatternSignal] = []
    sub = frame.tail(100).reset_index(drop=True)
    highs, lows = _find_swings(sub, 2)
    # Triple top
    if len(highs) >= 3:
        h1, h2, h3 = highs[-3], highs[-2], highs[-1]
        if h2 - h1 >= 4 and h3 - h2 >= 4:
            v1, v2, v3 = float(sub["high"].iloc[h1]), float(sub["high"].iloc[h2]), float(sub["high"].iloc[h3])
            if max(abs(v1 - v2), abs(v2 - v3), abs(v1 - v3)) / max(min(v1, v2, v3), 1.0) <= 0.06:
                neckline = float(sub["low"].iloc[h1:h3 + 1].min())
                last_close = float(sub["close"].iloc[-1])
                state = "confirmed" if last_close <= neckline * 1.015 else "forming"
                move = max(v1, v2, v3) - neckline
                patterns.append(
                    _build_pattern(
                        "Triple Top", "chart", "bearish", state, 1.3 if state == "confirmed" else 0.9,
                        "High" if state == "confirmed" else "Medium", volume_confirmed,
                        breakout_level=neckline, invalidation=max(v1, v2, v3) * 1.02,
                        measured_target=neckline - move, realistic_target=neckline - move * 0.65,
                        aggressive_target=neckline - move,
                        stretch_target=neckline - move * 1.2 if volume_confirmed and state == "confirmed" else None,
                        notes=["Three comparable swing highs with shared support underneath"],
                        start_index=_global_position(frame, len(sub), h1),
                        end_index=_global_position(frame, len(sub), len(sub) - 1),
                    )
                )
    # Triple bottom
    if len(lows) >= 3:
        l1, l2, l3 = lows[-3], lows[-2], lows[-1]
        if l2 - l1 >= 4 and l3 - l2 >= 4:
            v1, v2, v3 = float(sub["low"].iloc[l1]), float(sub["low"].iloc[l2]), float(sub["low"].iloc[l3])
            if max(abs(v1 - v2), abs(v2 - v3), abs(v1 - v3)) / max(min(v1, v2, v3), 1.0) <= 0.06:
                neckline = float(sub["high"].iloc[l1:l3 + 1].max())
                last_close = float(sub["close"].iloc[-1])
                state = "confirmed" if last_close >= neckline * 0.985 else "forming"
                move = neckline - min(v1, v2, v3)
                patterns.append(
                    _build_pattern(
                        "Triple Bottom", "chart", "bullish", state, 1.3 if state == "confirmed" else 0.9,
                        "High" if state == "confirmed" else "Medium", volume_confirmed,
                        breakout_level=neckline, invalidation=min(v1, v2, v3) * 0.98,
                        measured_target=neckline + move, realistic_target=neckline + move * 0.65,
                        aggressive_target=neckline + move,
                        stretch_target=neckline + move * 1.2 if volume_confirmed and state == "confirmed" else None,
                        notes=["Three comparable swing lows with shared resistance overhead"],
                        start_index=_global_position(frame, len(sub), l1),
                        end_index=_global_position(frame, len(sub), len(sub) - 1),
                    )
                )
    return patterns


def detect_patterns(frame: pd.DataFrame, volume_analysis: Dict[str, float | str | bool]) -> List[PatternSignal]:
    volume_confirmed = bool(volume_analysis["volume_confirmation"])
    detected: List[PatternSignal] = []
    detected.extend(_candlestick_patterns(frame))
    for detector in (_detect_double_bottom, _detect_double_top):
        pattern = detector(frame, volume_confirmed)
        if pattern is not None:
            detected.append(pattern)
    for inverse in (False, True):
        pattern = _detect_head_shoulders(frame, inverse, volume_confirmed)
        if pattern is not None:
            detected.append(pattern)
    detected.extend(_detect_triangle(frame, volume_confirmed))
    detected.extend(_detect_wedge(frame, volume_confirmed))
    detected.extend(_detect_flag(frame, volume_confirmed))
    cup = _detect_cup_handle(frame, volume_confirmed)
    if cup is not None:
        detected.append(cup)
    rect = _detect_rectangle(frame, volume_confirmed)
    if rect is not None:
        detected.append(rect)
    pennant = _detect_pennant(frame, volume_confirmed)
    if pennant is not None:
        detected.append(pennant)
    detected.extend(_detect_triple_top_bottom(frame, volume_confirmed))
    return detected


def score_patterns(patterns: List[PatternSignal]) -> Tuple[float, List[str], List[str], Optional[PatternSignal]]:
    if not patterns:
        return 0.0, [], [], None
    bullish_notes: List[str] = []
    bearish_notes: List[str] = []
    weighted_scores: List[float] = []
    primary: Optional[PatternSignal] = None
    best_rank = -10.0
    for pattern in patterns:
        state_factor = {"confirmed": 1.0, "forming": 0.55, "failed": -0.6, "invalid": -0.8}.get(pattern.state, 0.0)
        bias_factor = 1.0 if pattern.bias == "bullish" else -1.0 if pattern.bias == "bearish" else 0.0
        volume_factor = 1.15 if pattern.volume_confirmed else 0.9
        reliability_factor = {"High": 1.2, "Medium": 1.0, "Low": 0.7}.get(pattern.reliability_tier, 1.0)
        score = pattern.strength * state_factor * bias_factor * volume_factor * reliability_factor
        weighted_scores.append(score)
        description = f"{pattern.name} is {pattern.state}"
        if pattern.volume_confirmed:
            description += " with volume confirmation"
        if pattern.bias == "bullish":
            bullish_notes.append(description)
        elif pattern.bias == "bearish":
            bearish_notes.append(description)
        rank = abs(score) + (0.35 if pattern.state == "confirmed" else 0.0)
        if rank > best_rank:
            best_rank = rank
            primary = pattern
    total = _clip(float(np.sum(weighted_scores)), -3.0, 3.0)
    return total, bullish_notes, bearish_notes, primary

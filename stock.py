from pathlib import Path

script = r'''#!/usr/bin/env python3
"""
mkcl_technical_analyzer.py

A Windows-friendly stock chart analyzer for JSON OHLCV files in this format:
{
  "s": "ok",
  "t": [unix_ts, ...],
  "o": [open, ...],
  "h": [high, ...],
  "l": [low, ...],
  "c": [close, ...],
  "v": [volume, ...]
}

What it does:
- Opens a Windows file picker to select a .json file
- Loads OHLCV data
- Computes detailed technical indicators
- Generates a Buy / Hold / Sell decision
- Prints a detailed report
- Saves the report next to the input file
- Optionally saves a chart image if matplotlib is installed

Dependencies:
    pip install pandas numpy matplotlib
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except Exception:
    tk = None
    filedialog = None
    messagebox = None

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    print("Missing dependency:", exc)
    print("Install required packages with:")
    print("    pip install pandas numpy matplotlib")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False


# ----------------------------- Data Structures ----------------------------- #

@dataclass
class AnalysisResult:
    ticker_label: str
    decision: str
    confidence: str
    score: float
    latest_close: float
    report_text: str
    report_path: Optional[Path]
    chart_path: Optional[Path]


# ----------------------------- Utility Functions --------------------------- #

def safe_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if len(returns) < 2:
        return float("nan")
    return returns.std(ddof=0) * math.sqrt(periods_per_year)


def max_drawdown(close: pd.Series) -> float:
    if close.empty:
        return float("nan")
    roll_max = close.cummax()
    drawdown = close / roll_max - 1.0
    return drawdown.min()


def rolling_slope(series: pd.Series, window: int = 20) -> float:
    """Return normalized slope of the last window using linear regression."""
    s = series.dropna()
    if len(s) < window:
        return float("nan")
    y = s.iloc[-window:].values.astype(float)
    x = np.arange(window, dtype=float)
    slope, _ = np.polyfit(x, y, 1)
    return slope


def percent_change(a: float, b: float) -> float:
    if a == 0 or math.isnan(a) or math.isnan(b):
        return float("nan")
    return ((b / a) - 1.0) * 100.0


# ----------------------------- Input Handling ------------------------------ #

def select_json_file() -> Optional[Path]:
    if filedialog is None or tk is None:
        path = input("Enter full path to JSON file: ").strip().strip('"')
        return Path(path) if path else None

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_path = filedialog.askopenfilename(
        title="Select stock JSON file",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
    )
    root.destroy()

    if not file_path:
        return None
    return Path(file_path)


def load_json_ohlcv(file_path: Path) -> pd.DataFrame:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    required = ["t", "o", "h", "l", "c", "v"]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"Missing required keys in JSON: {missing}")

    lengths = {k: len(data[k]) for k in required}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Array lengths do not match: {lengths}")

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(data["t"], unit="s"),
        "open": pd.to_numeric(data["o"], errors="coerce"),
        "high": pd.to_numeric(data["h"], errors="coerce"),
        "low": pd.to_numeric(data["l"], errors="coerce"),
        "close": pd.to_numeric(data["c"], errors="coerce"),
        "volume": pd.to_numeric(data["v"], errors="coerce"),
    })

    df = df.dropna().sort_values("timestamp").reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid OHLCV rows found after parsing.")
    if len(df) < 60:
        raise ValueError("Need at least 60 rows for a meaningful technical analysis.")

    return df


# ----------------------------- Indicators ---------------------------------- #

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(method="bfill")


def macd(close: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(close, 12) - ema(close, 26)
    signal = ema(macd_line, 9)
    hist = macd_line - signal
    return macd_line, signal, hist


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = true_range(df)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    high = df["high"]
    low = df["low"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = true_range(df)
    atr_series = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / atr_series.replace(0, np.nan)

    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / atr_series.replace(0, np.nan)

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx_series = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return plus_di, minus_di, adx_series


def bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0):
    mid = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return mid, upper, lower


def stochastic_oscillator(df: pd.DataFrame, k_period: int = 14, d_period: int = 3):
    low_min = df["low"].rolling(k_period).min()
    high_max = df["high"].rolling(k_period).max()
    k = 100 * (df["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d = k.rolling(d_period).mean()
    return k, d


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff()).fillna(0)
    return (direction * df["volume"]).fillna(0).cumsum()


def mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    raw_money_flow = typical_price * df["volume"]

    positive_flow = pd.Series(
        np.where(typical_price > typical_price.shift(1), raw_money_flow, 0.0),
        index=df.index,
    )
    negative_flow = pd.Series(
        np.where(typical_price < typical_price.shift(1), raw_money_flow, 0.0),
        index=df.index,
    )

    pos_sum = positive_flow.rolling(period).sum()
    neg_sum = negative_flow.rolling(period).sum()
    money_ratio = pos_sum / neg_sum.replace(0, np.nan)
    mfi_series = 100 - (100 / (1 + money_ratio))
    return mfi_series


def pivot_points(df: pd.DataFrame) -> Dict[str, float]:
    last = df.iloc[-1]
    high = float(last["high"])
    low = float(last["low"])
    close = float(last["close"])

    pivot = (high + low + close) / 3.0
    r1 = 2 * pivot - low
    s1 = 2 * pivot - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)
    r3 = high + 2 * (pivot - low)
    s3 = low - 2 * (high - pivot)

    return {
        "pivot": pivot, "r1": r1, "r2": r2, "r3": r3,
        "s1": s1, "s2": s2, "s3": s3
    }


def fibonacci_levels(close: pd.Series) -> Dict[str, float]:
    recent = close.iloc[-120:] if len(close) >= 120 else close
    swing_high = float(recent.max())
    swing_low = float(recent.min())
    diff = swing_high - swing_low
    return {
        "swing_high": swing_high,
        "swing_low": swing_low,
        "23.6%": swing_high - 0.236 * diff,
        "38.2%": swing_high - 0.382 * diff,
        "50.0%": swing_high - 0.500 * diff,
        "61.8%": swing_high - 0.618 * diff,
        "78.6%": swing_high - 0.786 * diff,
    }


# ----------------------------- Analysis Engine ----------------------------- #

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for period in (5, 10, 20, 50, 100, 200):
        out[f"sma_{period}"] = sma(out["close"], period)
        out[f"ema_{period}"] = ema(out["close"], period)

    out["rsi_14"] = rsi(out["close"], 14)
    out["macd"], out["macd_signal"], out["macd_hist"] = macd(out["close"])
    out["atr_14"] = atr(out, 14)
    out["plus_di"], out["minus_di"], out["adx_14"] = adx(out, 14)
    out["bb_mid"], out["bb_upper"], out["bb_lower"] = bollinger_bands(out["close"], 20, 2.0)
    out["stoch_k"], out["stoch_d"] = stochastic_oscillator(out, 14, 3)
    out["obv"] = obv(out)
    out["mfi_14"] = mfi(out, 14)
    out["returns"] = out["close"].pct_change()

    return out


def classify_trend(latest: pd.Series) -> str:
    close = latest["close"]
    sma20 = latest["sma_20"]
    sma50 = latest["sma_50"]
    sma200 = latest["sma_200"]

    if pd.notna(sma20) and pd.notna(sma50) and pd.notna(sma200):
        if close > sma20 > sma50 > sma200:
            return "Strong Uptrend"
        if close < sma20 < sma50 < sma200:
            return "Strong Downtrend"
        if close > sma50 and sma20 > sma50:
            return "Moderate Uptrend"
        if close < sma50 and sma20 < sma50:
            return "Moderate Downtrend"
    return "Sideways / Transitional"


def compute_decision_score(df: pd.DataFrame) -> Tuple[float, Dict[str, float], List[str], List[str]]:
    latest = df.iloc[-1]
    prev = df.iloc[-2]

    score = 0.0
    parts: Dict[str, float] = {}
    bullish_reasons: List[str] = []
    bearish_reasons: List[str] = []

    close = float(latest["close"])

    # Trend / moving averages
    ma_score = 0.0
    for period, weight in [(20, 1.5), (50, 2.0), (200, 2.5)]:
        sma_val = latest.get(f"sma_{period}", np.nan)
        if pd.notna(sma_val):
            if close > sma_val:
                ma_score += weight
            else:
                ma_score -= weight
    parts["Moving Averages"] = ma_score
    score += ma_score

    # Momentum: RSI
    rsi_val = float(latest["rsi_14"])
    rsi_score = 0.0
    if rsi_val >= 65:
        rsi_score += 1.5
    elif 55 <= rsi_val < 65:
        rsi_score += 0.8
    elif 45 <= rsi_val < 55:
        rsi_score += 0.0
    elif 35 <= rsi_val < 45:
        rsi_score -= 0.8
    else:
        rsi_score -= 1.5
    parts["RSI"] = rsi_score
    score += rsi_score

    # MACD
    macd_score = 0.0
    if latest["macd"] > latest["macd_signal"]:
        macd_score += 1.5
        if latest["macd_hist"] > prev["macd_hist"]:
            macd_score += 0.5
    else:
        macd_score -= 1.5
        if latest["macd_hist"] < prev["macd_hist"]:
            macd_score -= 0.5
    parts["MACD"] = macd_score
    score += macd_score

    # ADX trend strength
    adx_score = 0.0
    adx_val = float(latest["adx_14"]) if pd.notna(latest["adx_14"]) else np.nan
    plus_di = float(latest["plus_di"]) if pd.notna(latest["plus_di"]) else np.nan
    minus_di = float(latest["minus_di"]) if pd.notna(latest["minus_di"]) else np.nan
    if pd.notna(adx_val):
        if adx_val >= 25:
            if plus_di > minus_di:
                adx_score += 1.2
            elif minus_di > plus_di:
                adx_score -= 1.2
    parts["ADX/DMI"] = adx_score
    score += adx_score

    # Volume confirmation via OBV
    obv_score = 0.0
    obv_slope = rolling_slope(df["obv"], 20)
    if pd.notna(obv_slope):
        if obv_slope > 0:
            obv_score += 0.8
        elif obv_slope < 0:
            obv_score -= 0.8
    parts["OBV"] = obv_score
    score += obv_score

    # Stochastic
    stoch_score = 0.0
    if pd.notna(latest["stoch_k"]) and pd.notna(latest["stoch_d"]):
        if latest["stoch_k"] > latest["stoch_d"] and latest["stoch_k"] < 80:
            stoch_score += 0.5
        elif latest["stoch_k"] < latest["stoch_d"] and latest["stoch_k"] > 20:
            stoch_score -= 0.5
    parts["Stochastic"] = stoch_score
    score += stoch_score

    # Position in Bollinger Bands
    bb_score = 0.0
    if pd.notna(latest["bb_upper"]) and pd.notna(latest["bb_lower"]):
        if close > latest["bb_mid"]:
            bb_score += 0.5
        else:
            bb_score -= 0.5
    parts["Bollinger"] = bb_score
    score += bb_score

    # Recent price structure
    structure_score = 0.0
    recent_high_20 = df["high"].iloc[-20:].max()
    recent_low_20 = df["low"].iloc[-20:].min()
    if close >= recent_high_20 * 0.985:
        structure_score += 1.2
    elif close <= recent_low_20 * 1.015:
        structure_score -= 1.2
    parts["Price Structure"] = structure_score
    score += structure_score

    # Reasons
    if close > latest["sma_20"]:
        bullish_reasons.append("Price is above the 20-day SMA")
    else:
        bearish_reasons.append("Price is below the 20-day SMA")

    if close > latest["sma_50"]:
        bullish_reasons.append("Price is above the 50-day SMA")
    else:
        bearish_reasons.append("Price is below the 50-day SMA")

    if pd.notna(latest["sma_200"]):
        if close > latest["sma_200"]:
            bullish_reasons.append("Price is above the 200-day SMA")
        else:
            bearish_reasons.append("Price is below the 200-day SMA")

    if pd.notna(rsi_val):
        if rsi_val >= 55:
            bullish_reasons.append(f"RSI is constructive at {rsi_val:.2f}")
        elif rsi_val <= 45:
            bearish_reasons.append(f"RSI is weak at {rsi_val:.2f}")

    if latest["macd"] > latest["macd_signal"]:
        bullish_reasons.append("MACD is above its signal line")
    else:
        bearish_reasons.append("MACD is below its signal line")

    if pd.notna(adx_val) and adx_val >= 25:
        if plus_di > minus_di:
            bullish_reasons.append(f"ADX confirms upward trend strength ({adx_val:.2f})")
        else:
            bearish_reasons.append(f"ADX confirms downward trend strength ({adx_val:.2f})")

    return score, parts, bullish_reasons, bearish_reasons


def score_to_decision(score: float) -> Tuple[str, str]:
    if score >= 4.0:
        return "BUY", "High"
    if score >= 1.0:
        return "HOLD", "Medium"
    if score > -1.0:
        return "HOLD", "Low"
    if score > -4.0:
        return "SELL", "Medium"
    return "SELL", "High"


def nearest_levels(close: float, pivots: Dict[str, float], fibs: Dict[str, float]) -> Tuple[List[float], List[float]]:
    support_candidates = sorted(
        [v for k, v in {**pivots, **fibs}.items() if isinstance(v, (int, float)) and v < close],
        reverse=True
    )
    resistance_candidates = sorted(
        [v for k, v in {**pivots, **fibs}.items() if isinstance(v, (int, float)) and v > close]
    )
    supports = support_candidates[:4]
    resistances = resistance_candidates[:4]
    return supports, resistances


def build_report(df: pd.DataFrame, file_path: Path, ticker_label: str = "Selected Stock") -> AnalysisResult:
    df = compute_indicators(df)

    latest = df.iloc[-1]
    prev_20 = df.iloc[-21] if len(df) > 21 else df.iloc[0]
    prev_60 = df.iloc[-61] if len(df) > 61 else df.iloc[0]
    prev_120 = df.iloc[-121] if len(df) > 121 else df.iloc[0]

    score, parts, bullish_reasons, bearish_reasons = compute_decision_score(df)
    decision, confidence = score_to_decision(score)

    pivots = pivot_points(df)
    fibs = fibonacci_levels(df["close"])
    supports, resistances = nearest_levels(float(latest["close"]), pivots, fibs)

    trend = classify_trend(latest)
    close = float(latest["close"])
    close_20d_change = percent_change(float(prev_20["close"]), close)
    close_60d_change = percent_change(float(prev_60["close"]), close)
    close_120d_change = percent_change(float(prev_120["close"]), close)
    vol = annualized_volatility(df["returns"])
    mdd = max_drawdown(df["close"])

    atr_pct = (float(latest["atr_14"]) / close * 100) if close else float("nan")

    report = []
    report.append("=" * 78)
    report.append(f"TECHNICAL ANALYSIS REPORT - {ticker_label}")
    report.append("=" * 78)
    report.append(f"Input file           : {file_path}")
    report.append(f"Data start           : {df['timestamp'].iloc[0]}")
    report.append(f"Data end             : {df['timestamp'].iloc[-1]}")
    report.append(f"Rows analyzed        : {len(df)}")
    report.append("")
    report.append("FINAL DECISION")
    report.append("-" * 78)
    report.append(f"Decision             : {decision}")
    report.append(f"Confidence           : {confidence}")
    report.append(f"Composite score      : {score:.2f}")
    report.append(f"Trend classification : {trend}")
    report.append("")
    report.append("LATEST PRICE SNAPSHOT")
    report.append("-" * 78)
    report.append(f"Close                : {close:.2f}")
    report.append(f"Open                 : {latest['open']:.2f}")
    report.append(f"High                 : {latest['high']:.2f}")
    report.append(f"Low                  : {latest['low']:.2f}")
    report.append(f"Volume               : {latest['volume']:.0f}")
    report.append("")
    report.append("TREND & MOMENTUM")
    report.append("-" * 78)
    report.append(f"SMA 20 / 50 / 200    : {latest['sma_20']:.2f} / {latest['sma_50']:.2f} / {latest['sma_200']:.2f}")
    report.append(f"EMA 20 / 50 / 200    : {latest['ema_20']:.2f} / {latest['ema_50']:.2f} / {latest['ema_200']:.2f}")
    report.append(f"RSI(14)              : {latest['rsi_14']:.2f}")
    report.append(f"MACD                 : {latest['macd']:.2f}")
    report.append(f"MACD Signal          : {latest['macd_signal']:.2f}")
    report.append(f"MACD Histogram       : {latest['macd_hist']:.2f}")
    report.append(f"ADX(14)              : {latest['adx_14']:.2f}")
    report.append(f"+DI / -DI            : {latest['plus_di']:.2f} / {latest['minus_di']:.2f}")
    report.append(f"Stochastic %K / %D   : {latest['stoch_k']:.2f} / {latest['stoch_d']:.2f}")
    report.append(f"MFI(14)              : {latest['mfi_14']:.2f}")
    report.append("")
    report.append("VOLATILITY & RISK")
    report.append("-" * 78)
    report.append(f"ATR(14)              : {latest['atr_14']:.2f}")
    report.append(f"ATR % of price       : {atr_pct:.2f}%")
    report.append(f"Annualized volatility: {vol * 100:.2f}%")
    report.append(f"Max drawdown         : {mdd * 100:.2f}%")
    report.append("")
    report.append("PERFORMANCE")
    report.append("-" * 78)
    report.append(f"20-session change    : {close_20d_change:.2f}%")
    report.append(f"60-session change    : {close_60d_change:.2f}%")
    report.append(f"120-session change   : {close_120d_change:.2f}%")
    report.append("")
    report.append("BOLLINGER BANDS")
    report.append("-" * 78)
    report.append(f"Lower / Mid / Upper  : {latest['bb_lower']:.2f} / {latest['bb_mid']:.2f} / {latest['bb_upper']:.2f}")
    report.append("")
    report.append("PIVOT & FIB LEVELS")
    report.append("-" * 78)
    report.append(f"Pivot / R1 / R2 / R3 : {pivots['pivot']:.2f} / {pivots['r1']:.2f} / {pivots['r2']:.2f} / {pivots['r3']:.2f}")
    report.append(f"Pivot / S1 / S2 / S3 : {pivots['pivot']:.2f} / {pivots['s1']:.2f} / {pivots['s2']:.2f} / {pivots['s3']:.2f}")
    report.append(f"Fib swing low/high   : {fibs['swing_low']:.2f} / {fibs['swing_high']:.2f}")
    report.append(
        "Nearest supports     : " +
        (", ".join(f"{x:.2f}" for x in supports) if supports else "N/A")
    )
    report.append(
        "Nearest resistances  : " +
        (", ".join(f"{x:.2f}" for x in resistances) if resistances else "N/A")
    )
    report.append("")
    report.append("DECISION BREAKDOWN")
    report.append("-" * 78)
    for name, value in parts.items():
        report.append(f"{name:<20} : {value:+.2f}")
    report.append("")
    report.append("BULLISH FACTORS")
    report.append("-" * 78)
    if bullish_reasons:
        for reason in bullish_reasons:
            report.append(f"- {reason}")
    else:
        report.append("- None")
    report.append("")
    report.append("BEARISH FACTORS")
    report.append("-" * 78)
    if bearish_reasons:
        for reason in bearish_reasons:
            report.append(f"- {reason}")
    else:
        report.append("- None")
    report.append("")
    report.append("INTERPRETATION")
    report.append("-" * 78)

    if decision == "BUY":
        report.append(
            "The stock shows enough alignment in trend, momentum, and market structure "
            "to justify a Buy bias. This does not guarantee immediate upside, but the "
            "technical evidence currently favors accumulation over distribution."
        )
    elif decision == "SELL":
        report.append(
            "The stock shows enough weakness in trend, momentum, and/or support structure "
            "to justify a Sell bias. Technically, sellers appear to have the advantage "
            "unless the stock reclaims key resistance levels."
        )
    else:
        report.append(
            "The stock is in a mixed technical state. Some signals may be constructive, "
            "but not enough to justify a strong Buy. Likewise, weakness is not severe "
            "enough to force a clear Sell in every case. Hold means wait for confirmation."
        )

    report.append("")
    report.append("SUGGESTED ACTION FRAMEWORK")
    report.append("-" * 78)

    stop_hint = supports[0] if supports else close * 0.97
    target_hint = resistances[0] if resistances else close * 1.03

    if decision == "BUY":
        report.append(f"- Prefer entries on pullbacks that hold above support near {stop_hint:.2f}.")
        report.append(f"- Initial upside watch zone: {target_hint:.2f}.")
        report.append(f"- Risk management: a close below {stop_hint:.2f} weakens the setup.")
    elif decision == "SELL":
        report.append(f"- Avoid fresh longs unless price reclaims resistance around {target_hint:.2f}.")
        report.append(f"- If support near {stop_hint:.2f} fails, downside risk can expand.")
        report.append("- Risk management matters because oversold bounces can happen anytime.")
    else:
        report.append(f"- Watch support around {stop_hint:.2f}.")
        report.append(f"- Watch resistance around {target_hint:.2f}.")
        report.append("- A breakout above resistance or breakdown below support should resolve the Hold state.")

    report.append("")
    report.append("DISCLAIMER")
    report.append("-" * 78)
    report.append(
        "This script provides technical analysis only. It is not financial advice. "
        "Always combine chart analysis with fundamentals, liquidity, corporate actions, "
        "and your own risk tolerance."
    )
    report.append("=" * 78)

    report_text = "\n".join(report)

    report_path = file_path.with_name(file_path.stem + "_technical_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    chart_path: Optional[Path] = None
    if HAS_MATPLOTLIB:
        chart_path = save_chart(df, file_path)

    return AnalysisResult(
        ticker_label=ticker_label,
        decision=decision,
        confidence=confidence,
        score=score,
        latest_close=close,
        report_text=report_text,
        report_path=report_path,
        chart_path=chart_path,
    )


# ----------------------------- Plotting ------------------------------------ #

def save_chart(df: pd.DataFrame, file_path: Path) -> Optional[Path]:
    try:
        fig = plt.figure(figsize=(14, 8))
        ax = fig.add_subplot(111)

        ax.plot(df["timestamp"], df["close"], label="Close")
        ax.plot(df["timestamp"], df["sma_20"], label="SMA 20")
        ax.plot(df["timestamp"], df["sma_50"], label="SMA 50")
        if df["sma_200"].notna().any():
            ax.plot(df["timestamp"], df["sma_200"], label="SMA 200")

        ax.set_title("Technical Analysis Chart")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        ax.grid(True, alpha=0.3)

        output = file_path.with_name(file_path.stem + "_chart.png")
        plt.tight_layout()
        plt.savefig(output, dpi=150)
        plt.close(fig)
        return output
    except Exception:
        return None


# ----------------------------- Main ---------------------------------------- #

def main():
    try:
        file_path = select_json_file()
        if not file_path:
            print("No file selected. Exiting.")
            return

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        df = load_json_ohlcv(file_path)
        result = build_report(df, file_path, ticker_label=file_path.stem)

        print(result.report_text)
        print()
        print(f"Report saved to: {result.report_path}")
        if result.chart_path:
            print(f"Chart saved to : {result.chart_path}")

        if messagebox is not None and tk is not None:
            root = tk.Tk()
            root.withdraw()
            messagebox.showinfo(
                "Analysis complete",
                f"Decision: {result.decision}\n"
                f"Confidence: {result.confidence}\n"
                f"Report: {result.report_path}\n"
                f"Chart: {result.chart_path if result.chart_path else 'Not created'}"
            )
            root.destroy()

    except Exception as exc:
        message = f"Error: {exc}"
        print(message)
        if messagebox is not None and tk is not None:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Technical Analyzer Error", message)
            root.destroy()
        sys.exit(1)


if __name__ == "__main__":
    main()
'''

path = Path("/mnt/data/mkcl_technical_analyzer.py")
path.write_text(script, encoding="utf-8")
print(f"Wrote {path}")

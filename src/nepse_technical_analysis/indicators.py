from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .models import MomentumHealth, RiskMetrics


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
    result = 100 - (100 / (1 + rs))
    return result.bfill()


def macd(close: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(close, 12) - ema(close, 26)
    signal = ema(macd_line, 9)
    hist = macd_line - signal
    return macd_line, signal, hist


def true_range(frame: pd.DataFrame) -> pd.Series:
    previous_close = frame["close"].shift(1)
    tr1 = frame["high"] - frame["low"]
    tr2 = (frame["high"] - previous_close).abs()
    tr3 = (frame["low"] - previous_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = true_range(frame)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def adx(frame: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    high = frame["high"]
    low = frame["low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_series = atr(frame, period)
    plus_di = 100 * pd.Series(plus_dm, index=frame.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / atr_series.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=frame.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / atr_series.replace(0, np.nan)
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx_series = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return plus_di, minus_di, adx_series


def bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return mid, upper, lower


def stochastic_oscillator(frame: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
    low_min = frame["low"].rolling(k_period).min()
    high_max = frame["high"].rolling(k_period).max()
    k = 100 * (frame["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d = k.rolling(d_period).mean()
    return k, d


def obv(frame: pd.DataFrame) -> pd.Series:
    direction = np.sign(frame["close"].diff()).fillna(0)
    return (direction * frame["volume"]).fillna(0).cumsum()


def mfi(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    typical_price = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    raw_money_flow = typical_price * frame["volume"]
    positive = pd.Series(
        np.where(typical_price > typical_price.shift(1), raw_money_flow, 0.0),
        index=frame.index,
    )
    negative = pd.Series(
        np.where(typical_price < typical_price.shift(1), raw_money_flow, 0.0),
        index=frame.index,
    )
    ratio = positive.rolling(period).sum() / negative.rolling(period).sum().replace(0, np.nan)
    return 100 - (100 / (1 + ratio))


# ----------------------------- NEW ADVANCED INDICATORS ----------------------------- #


def vwap(frame: pd.DataFrame) -> pd.Series:
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    cumulative_tp_vol = (typical * frame["volume"]).cumsum()
    cumulative_vol = frame["volume"].cumsum()
    return cumulative_tp_vol / cumulative_vol.replace(0, np.nan)


def ichimoku(frame: pd.DataFrame) -> Dict[str, pd.Series]:
    high_9 = frame["high"].rolling(9).max()
    low_9 = frame["low"].rolling(9).min()
    tenkan = (high_9 + low_9) / 2.0

    high_26 = frame["high"].rolling(26).max()
    low_26 = frame["low"].rolling(26).min()
    kijun = (high_26 + low_26) / 2.0

    senkou_a = ((tenkan + kijun) / 2.0).shift(26)

    high_52 = frame["high"].rolling(52).max()
    low_52 = frame["low"].rolling(52).min()
    senkou_b = ((high_52 + low_52) / 2.0).shift(26)

    chikou = frame["close"].shift(-26)

    return {
        "tenkan": tenkan,
        "kijun": kijun,
        "senkou_a": senkou_a,
        "senkou_b": senkou_b,
        "chikou": chikou,
    }


def parabolic_sar(frame: pd.DataFrame, af_step: float = 0.02, af_max: float = 0.2) -> pd.Series:
    length = len(frame)
    sar = pd.Series(np.nan, index=frame.index)
    if length < 2:
        return sar

    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    close = frame["close"].to_numpy(dtype=float)

    # Initialize
    bull = True
    ep = high[0]
    sar_val = low[0]
    af = af_step

    for i in range(1, length):
        if bull:
            sar_val = sar_val + af * (ep - sar_val)
            if i >= 2:
                sar_val = min(sar_val, low[i - 1], low[i - 2])
            if low[i] < sar_val:
                bull = False
                sar.iloc[i] = ep
                sar_val = ep
                ep = low[i]
                af = af_step
            else:
                sar.iloc[i] = sar_val
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:
            sar_val = sar_val + af * (ep - sar_val)
            if i >= 2:
                sar_val = max(sar_val, high[i - 1], high[i - 2])
            if high[i] > sar_val:
                bull = True
                sar.iloc[i] = ep
                sar_val = ep
                ep = high[i]
                af = af_step
            else:
                sar.iloc[i] = sar_val
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)
    return sar


def cci(frame: pd.DataFrame, period: int = 20) -> pd.Series:
    tp = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    sma_tp = tp.rolling(period).mean()
    mean_dev = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    return (tp - sma_tp) / (0.015 * mean_dev.replace(0, np.nan))


def williams_r(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    highest_high = frame["high"].rolling(period).max()
    lowest_low = frame["low"].rolling(period).min()
    return -100 * (highest_high - frame["close"]) / (highest_high - lowest_low).replace(0, np.nan)


def roc(close: pd.Series, period: int = 12) -> pd.Series:
    return ((close / close.shift(period)) - 1.0) * 100.0


# ----------------------------- DIVERGENCE DETECTION ----------------------------- #


def _find_swings(series: pd.Series, window: int = 3) -> Tuple[List[int], List[int]]:
    highs: List[int] = []
    lows: List[int] = []
    for i in range(window, len(series) - window):
        local = series.iloc[i - window:i + window + 1]
        if series.iloc[i] == local.max():
            highs.append(i)
        if series.iloc[i] == local.min():
            lows.append(i)
    return highs, lows


def detect_rsi_divergence(frame: pd.DataFrame) -> Optional[str]:
    close = frame["close"].reset_index(drop=True)
    rsi_series = frame["rsi_14"].reset_index(drop=True)
    if len(close) < 20:
        return None

    price_highs, price_lows = _find_swings(close, 3)
    rsi_highs, rsi_lows = _find_swings(rsi_series, 3)

    # Bearish regular divergence: price higher high, RSI lower high
    if len(price_highs) >= 2 and len(rsi_highs) >= 2:
        ph1, ph2 = price_highs[-2], price_highs[-1]
        rh1, rh2 = None, None
        for rh in rsi_highs:
            if abs(rh - ph1) <= 3:
                rh1 = rh
            if abs(rh - ph2) <= 3:
                rh2 = rh
        if rh1 is not None and rh2 is not None:
            if close.iloc[ph2] > close.iloc[ph1] and rsi_series.iloc[rh2] < rsi_series.iloc[rh1] - 2:
                if ph2 >= len(close) - 15:
                    return "bearish"

    # Bullish regular divergence: price lower low, RSI higher low
    if len(price_lows) >= 2 and len(rsi_lows) >= 2:
        pl1, pl2 = price_lows[-2], price_lows[-1]
        rl1, rl2 = None, None
        for rl in rsi_lows:
            if abs(rl - pl1) <= 3:
                rl1 = rl
            if abs(rl - pl2) <= 3:
                rl2 = rl
        if rl1 is not None and rl2 is not None:
            if close.iloc[pl2] < close.iloc[pl1] and rsi_series.iloc[rl2] > rsi_series.iloc[rl1] + 2:
                if pl2 >= len(close) - 15:
                    return "bullish"
    return None


def detect_macd_divergence(frame: pd.DataFrame) -> Optional[str]:
    close = frame["close"].reset_index(drop=True)
    macd_series = frame["macd"].reset_index(drop=True)
    if len(close) < 20:
        return None

    price_highs, price_lows = _find_swings(close, 3)
    macd_highs, macd_lows = _find_swings(macd_series, 3)

    if len(price_highs) >= 2 and len(macd_highs) >= 2:
        ph1, ph2 = price_highs[-2], price_highs[-1]
        mh1, mh2 = None, None
        for mh in macd_highs:
            if abs(mh - ph1) <= 3:
                mh1 = mh
            if abs(mh - ph2) <= 3:
                mh2 = mh
        if mh1 is not None and mh2 is not None:
            if close.iloc[ph2] > close.iloc[ph1] and macd_series.iloc[mh2] < macd_series.iloc[mh1]:
                if ph2 >= len(close) - 15:
                    return "bearish"

    if len(price_lows) >= 2 and len(macd_lows) >= 2:
        pl1, pl2 = price_lows[-2], price_lows[-1]
        ml1, ml2 = None, None
        for ml in macd_lows:
            if abs(ml - pl1) <= 3:
                ml1 = ml
            if abs(ml - pl2) <= 3:
                ml2 = ml
        if ml1 is not None and ml2 is not None:
            if close.iloc[pl2] < close.iloc[pl1] and macd_series.iloc[ml2] > macd_series.iloc[ml1]:
                if pl2 >= len(close) - 15:
                    return "bullish"
    return None


# ----------------------------- REGIME DETECTION ----------------------------- #


def detect_market_regime(frame: pd.DataFrame) -> str:
    latest = frame.iloc[-1]
    adx_val = float(latest["adx_14"]) if pd.notna(latest["adx_14"]) else 0.0
    bb_width = float(latest["bb_upper"] - latest["bb_lower"]) if pd.notna(latest["bb_upper"]) and pd.notna(latest["bb_lower"]) else 0.0
    close_mean = float(frame["close"].mean())
    bb_width_pct = bb_width / close_mean * 100 if close_mean else 0.0

    returns = frame["returns"].dropna()
    daily_vol = float(returns.std(ddof=0)) if len(returns) > 1 else 0.0
    vol_annual = daily_vol * np.sqrt(252) * 100

    if adx_val >= 30 and bb_width_pct > 4:
        return "Strong Trend"
    if adx_val >= 25 and bb_width_pct > 3:
        return "Trending"
    if adx_val < 20 and bb_width_pct < 2.5 and vol_annual < 40:
        return "Range-Bound"
    if vol_annual > 50 and adx_val < 25:
        return "Volatile Chop"
    if adx_val < 20 and vol_annual < 30:
        return "Quiet Accumulation"
    return "Transitional"


# ----------------------------- RISK METRICS ----------------------------- #


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    clean = returns.dropna()
    if len(clean) < 2:
        return float("nan")
    return clean.std(ddof=0) * math.sqrt(periods_per_year)


def max_drawdown(close: pd.Series) -> float:
    if close.empty:
        return float("nan")
    rolling_max = close.cummax()
    drawdown = close / rolling_max - 1.0
    return float(drawdown.min())


def compute_risk_metrics(frame: pd.DataFrame) -> RiskMetrics:
    close = frame["close"]
    returns = frame["returns"].dropna()
    latest = frame.iloc[-1]
    current_price = float(latest["close"])
    atr_val = float(latest["atr_14"]) if pd.notna(latest["atr_14"]) else 0.0
    atr_pct = atr_val / current_price * 100 if current_price else 0.0

    ann_vol = annualized_volatility(returns)
    ann_vol_pct = float(ann_vol * 100)
    mdd = max_drawdown(close)
    mdd_pct = float(mdd * 100)

    # Sharpe (assume 0% risk-free for simplicity)
    ann_return = float(returns.mean() * 252 * 100) if len(returns) > 1 else 0.0
    sharpe = ann_return / ann_vol_pct if ann_vol_pct > 0 else 0.0

    # Sortino
    downside = returns[returns < 0]
    downside_std = float(downside.std(ddof=0) * np.sqrt(252)) if len(downside) > 1 else 0.0
    sortino = ann_return / (downside_std * 100) if downside_std > 0 else 0.0

    # Calmar
    calmar = ann_return / abs(mdd_pct) if mdd_pct != 0 else 0.0

    # VaR 95% historical
    var_95 = float(returns.quantile(0.05) * 100) if not returns.empty else 0.0

    # Expected move 5 days
    expected_move_5d = float(daily_std * np.sqrt(5) * 100) if (daily_std := (ann_vol / np.sqrt(252) if ann_vol > 0 else 0)) else 0.0

    if ann_vol_pct < 25 and abs(mdd_pct) < 15:
        heat = "Low"
    elif ann_vol_pct < 40 and abs(mdd_pct) < 25:
        heat = "Moderate"
    elif ann_vol_pct < 60 and abs(mdd_pct) < 35:
        heat = "High"
    else:
        heat = "Extreme"

    return RiskMetrics(
        atr_14=round(atr_val, 2),
        atr_pct=round(atr_pct, 2),
        annualized_volatility_pct=round(ann_vol_pct, 2),
        max_drawdown_pct=round(mdd_pct, 2),
        sharpe_ratio=round(sharpe, 2),
        sortino_ratio=round(sortino, 2),
        calmar_ratio=round(calmar, 2),
        var_95_pct=round(var_95, 2),
        expected_move_5d_pct=round(expected_move_5d, 2),
        risk_heat=heat,
    )


# ----------------------------- MOMENTUM HEALTH ----------------------------- #


def assess_momentum_health(frame: pd.DataFrame) -> MomentumHealth:
    latest = frame.iloc[-1]
    prev = frame.iloc[-5]
    rsi_val = float(latest["rsi_14"]) if pd.notna(latest["rsi_14"]) else 50.0
    macd_hist_now = float(latest["macd_hist"]) if pd.notna(latest["macd_hist"]) else 0.0
    macd_hist_then = float(prev["macd_hist"]) if pd.notna(prev["macd_hist"]) else 0.0
    obv_now = float(latest["obv"]) if pd.notna(latest["obv"]) else 0.0
    obv_then = float(prev["obv"]) if pd.notna(prev["obv"]) else 0.0

    rsi_div = detect_rsi_divergence(frame)
    macd_div = detect_macd_divergence(frame)

    momentum_rising = macd_hist_now > macd_hist_then
    volume_rising = obv_now > obv_then
    rsi_extreme = rsi_val > 70 or rsi_val < 30
    rsi_fading = (rsi_val > 60 and momentum_rising is False) or (rsi_val < 40 and momentum_rising is True)

    if rsi_div == "bearish" or macd_div == "bearish":
        classification = "Peaking" if rsi_val > 55 else "Turning"
        description = "Momentum is showing bearish divergence. The rally may be losing steam even if price looks strong."
    elif rsi_div == "bullish" or macd_div == "bullish":
        classification = "Building" if rsi_val < 50 else "Turning"
        description = "Momentum is showing bullish divergence. Selling pressure may be exhausting."
    elif momentum_rising and volume_rising and not rsi_extreme:
        classification = "Building"
        description = "Momentum and volume are both rising in a healthy way. The trend has energy."
    elif rsi_extreme and rsi_fading:
        classification = "Peaking"
        description = "Momentum is at an extreme and starting to fade. Caution is warranted."
    elif momentum_rising is False and volume_rising is False:
        classification = "Fading"
        description = "Both momentum and volume are declining. The current move is losing support."
    else:
        classification = "Neutral"
        description = "Momentum is mixed without a clear directional signature."

    return MomentumHealth(
        classification=classification,
        description=description,
        rsi_divergence=rsi_div,
        macd_divergence=macd_div,
    )


# ----------------------------- UTILITY ----------------------------- #


def rolling_slope(series: pd.Series, window: int = 20) -> float:
    clean = series.dropna()
    if len(clean) < window:
        return float("nan")
    y = clean.iloc[-window:].to_numpy(dtype=float)
    x = np.arange(window, dtype=float)
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def percent_change(start: float, end: float) -> float:
    if start == 0 or np.isnan(start) or np.isnan(end):
        return float("nan")
    return ((end / start) - 1.0) * 100.0


def _safe_std(series: pd.Series, fallback: float = 1.0) -> float:
    value = float(series.dropna().std(ddof=0)) if not series.dropna().empty else float("nan")
    if np.isnan(value) or value == 0:
        return fallback
    return value


def _clip(value: float, minimum: float, maximum: float) -> float:
    return float(max(minimum, min(maximum, value)))


# ----------------------------- INDICATOR COMPUTATION ----------------------------- #


def compute_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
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
    out["volume_sma_20"] = sma(out["volume"], 20)
    out["volume_sma_50"] = sma(out["volume"], 50)
    out["relative_volume"] = out["volume"] / out["volume_sma_20"].replace(0, np.nan)
    out["price_volume_trend"] = (out["close"].pct_change().fillna(0.0) * out["volume"]).cumsum()
    close_location_value = (
        ((out["close"] - out["low"]) - (out["high"] - out["close"]))
        / (out["high"] - out["low"]).replace(0, np.nan)
    ).fillna(0.0)
    out["adl"] = (close_location_value * out["volume"]).cumsum()
    out["returns"] = out["close"].pct_change()

    # New indicators
    out["vwap"] = vwap(out)
    ichimoku_data = ichimoku(out)
    out["tenkan"] = ichimoku_data["tenkan"]
    out["kijun"] = ichimoku_data["kijun"]
    out["senkou_a"] = ichimoku_data["senkou_a"]
    out["senkou_b"] = ichimoku_data["senkou_b"]
    out["chikou"] = ichimoku_data["chikou"]
    out["psar"] = parabolic_sar(out)
    out["cci_20"] = cci(out, 20)
    out["williams_r"] = williams_r(out, 14)
    out["roc_12"] = roc(out["close"], 12)
    return out


def compute_volume_analysis(frame: pd.DataFrame) -> Dict[str, float | str | bool]:
    latest = frame.iloc[-1]
    recent = frame.tail(20)
    prior_window = frame.iloc[-21:-1] if len(frame) > 21 else frame.iloc[:-1]
    recent_close_change = float(recent["close"].iloc[-1] - recent["close"].iloc[0])
    recent_volume_slope = rolling_slope(frame["volume_sma_20"].fillna(frame["volume"]), 20)
    pvt_slope = rolling_slope(frame["price_volume_trend"], 20)
    adl_slope = rolling_slope(frame["adl"], 20)
    relative_volume = float(latest["relative_volume"]) if pd.notna(latest["relative_volume"]) else 1.0
    prior_high = float(prior_window["high"].max()) if not prior_window.empty else float(frame["high"].iloc[-20:].max())
    prior_low = float(prior_window["low"].min()) if not prior_window.empty else float(frame["low"].iloc[-20:].min())
    price_breakout = latest["close"] >= prior_high * 0.985
    price_breakdown = latest["close"] <= prior_low * 1.015
    volume_confirmation = bool(relative_volume >= 1.0 and ((price_breakout and recent_close_change > 0) or (price_breakdown and recent_close_change < 0)))
    direction_strength = np.sign(recent_close_change) * relative_volume
    accumulation_distribution_bias = (adl_slope + pvt_slope) / 2 if not np.isnan(adl_slope + pvt_slope) else 0.0

    if accumulation_distribution_bias > 0 and recent_close_change > 0:
        bias_label = "Accumulation"
    elif accumulation_distribution_bias < 0 and recent_close_change < 0:
        bias_label = "Distribution"
    else:
        bias_label = "Mixed"

    volume_score = _clip(
        (relative_volume - 1.0) * 1.5
        + _clip(recent_volume_slope / max(float(latest["volume_sma_20"]) if pd.notna(latest["volume_sma_20"]) else 1.0, 1.0), -1.0, 1.0)
        + _clip(accumulation_distribution_bias / max(abs(pvt_slope) + abs(adl_slope), 1.0), -1.0, 1.0)
        + (0.5 if volume_confirmation else -0.2 if price_breakout or price_breakdown else 0.0),
        -2.0,
        2.0,
    )

    return {
        "volume_sma_20": round(float(latest["volume_sma_20"]) if pd.notna(latest["volume_sma_20"]) else float(latest["volume"]), 2),
        "relative_volume": round(relative_volume, 3),
        "volume_trend": "Rising" if recent_volume_slope > 0 else "Falling" if recent_volume_slope < 0 else "Flat",
        "volume_confirmation": volume_confirmation,
        "accumulation_distribution_bias": bias_label,
        "price_volume_trend_slope": round(float(pvt_slope), 4) if not np.isnan(pvt_slope) else 0.0,
        "adl_slope": round(float(adl_slope), 4) if not np.isnan(adl_slope) else 0.0,
        "volume_score": round(float(volume_score), 3),
        "directional_participation": round(float(direction_strength), 3),
    }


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


def compute_decision_score(
    frame: pd.DataFrame,
    volume_analysis: Dict[str, float | str | bool] | None = None,
) -> Tuple[float, Dict[str, float], List[str], List[str]]:
    latest = frame.iloc[-1]
    previous = frame.iloc[-2]
    close = float(latest["close"])
    atr_unit = max(float(latest["atr_14"]) if pd.notna(latest["atr_14"]) else 0.0, _safe_std(frame["close"].diff(), 1.0))
    volume_analysis = volume_analysis or compute_volume_analysis(frame)
    regime = detect_market_regime(frame)

    score = 0.0
    parts: Dict[str, float] = {}
    bullish: List[str] = []
    bearish: List[str] = []

    # Regime-aware weights
    weights = {
        "ma": {"Strong Trend": 2.0, "Trending": 1.8, "Range-Bound": 1.2, "Volatile Chop": 1.0, "Quiet Accumulation": 1.3, "Transitional": 1.5}.get(regime, 1.5),
        "rsi": {"Strong Trend": 0.8, "Trending": 1.0, "Range-Bound": 1.8, "Volatile Chop": 1.2, "Quiet Accumulation": 1.0, "Transitional": 1.2}.get(regime, 1.2),
        "macd": {"Strong Trend": 1.5, "Trending": 1.4, "Range-Bound": 1.0, "Volatile Chop": 0.8, "Quiet Accumulation": 1.2, "Transitional": 1.2}.get(regime, 1.2),
        "adx": {"Strong Trend": 1.5, "Trending": 1.4, "Range-Bound": 0.6, "Volatile Chop": 0.5, "Quiet Accumulation": 0.8, "Transitional": 1.0}.get(regime, 1.0),
        "bb": {"Strong Trend": 0.8, "Trending": 0.9, "Range-Bound": 1.5, "Volatile Chop": 1.2, "Quiet Accumulation": 1.0, "Transitional": 1.1}.get(regime, 1.0),
        "volume": 1.0,
        "stoch": {"Strong Trend": 0.6, "Trending": 0.8, "Range-Bound": 1.4, "Volatile Chop": 1.0, "Quiet Accumulation": 0.9, "Transitional": 1.0}.get(regime, 1.0),
        "structure": 1.0,
    }

    # Moving averages (adaptive)
    ma_components: List[float] = []
    for period in (20, 50, 200):
        sma_value = latest.get(f"sma_{period}", np.nan)
        if pd.notna(sma_value):
            ma_components.append(_clip((close - float(sma_value)) / atr_unit, -2.0, 2.0))
    ma_score = float(np.mean(ma_components) * 1.8 * weights["ma"]) if ma_components else 0.0
    parts["Moving Averages"] = ma_score
    score += ma_score

    # RSI
    rsi_value = float(latest["rsi_14"])
    rsi_score = _clip((rsi_value - 50.0) / 12.0, -1.5, 1.5) * weights["rsi"]
    parts["RSI"] = rsi_score
    score += rsi_score

    # MACD
    macd_scale = _safe_std(frame["macd_hist"].tail(60), 0.5)
    macd_score = _clip(float(latest["macd"] - latest["macd_signal"]) / macd_scale, -2.0, 2.0) * weights["macd"]
    macd_score += _clip(float(latest["macd_hist"] - previous["macd_hist"]) / macd_scale, -0.5, 0.5) * weights["macd"]
    parts["MACD"] = macd_score
    score += macd_score

    # ADX
    adx_value = float(latest["adx_14"]) if pd.notna(latest["adx_14"]) else np.nan
    plus_di = float(latest["plus_di"]) if pd.notna(latest["plus_di"]) else np.nan
    minus_di = float(latest["minus_di"]) if pd.notna(latest["minus_di"]) else np.nan
    adx_score = 0.0
    if pd.notna(adx_value) and adx_value >= 20:
        directional_edge = (plus_di - minus_di) / max(abs(plus_di) + abs(minus_di), 1.0)
        adx_score = _clip((adx_value / 25.0 - 1.0) * 0.8 + directional_edge * 1.4, -1.5, 1.5) * weights["adx"]
    parts["ADX/DMI"] = adx_score
    score += adx_score

    # OBV
    obv_slope = rolling_slope(frame["obv"], 20)
    obv_score = _clip(obv_slope / max(abs(obv_slope), 1.0), -0.8, 0.8)
    parts["OBV"] = obv_score
    score += obv_score

    # Stochastic
    stoch_score = 0.0
    if pd.notna(latest["stoch_k"]) and pd.notna(latest["stoch_d"]):
        stoch_score = _clip(float(latest["stoch_k"] - latest["stoch_d"]) / 18.0, -1.0, 1.0) * weights["stoch"]
    parts["Stochastic"] = stoch_score
    score += stoch_score

    # Bollinger
    bb_width = max(float(latest["bb_upper"] - latest["bb_lower"]) if pd.notna(latest["bb_upper"]) and pd.notna(latest["bb_lower"]) else atr_unit, atr_unit)
    bb_score = _clip((close - float(latest["bb_mid"])) / bb_width * 2.0, -1.0, 1.0) * weights["bb"]
    parts["Bollinger"] = bb_score
    score += bb_score

    # Price structure
    recent_high = frame["high"].iloc[-20:].max()
    recent_low = frame["low"].iloc[-20:].min()
    price_range = max(float(recent_high - recent_low), atr_unit)
    structure_position = ((close - float(recent_low)) / price_range) * 2.0 - 1.0
    structure_score = _clip(structure_position, -1.2, 1.2) * weights["structure"]
    parts["Price Structure"] = structure_score
    score += structure_score

    # Volume
    volume_score = float(volume_analysis["volume_score"]) * weights["volume"]
    parts["Volume"] = volume_score
    score += volume_score

    # Confluence multiplier
    directional_scores = [ma_score, rsi_score, macd_score, adx_score, bb_score, stoch_score, structure_score, volume_score]
    bullish_count = sum(1 for s in directional_scores if s > 0.3)
    bearish_count = sum(1 for s in directional_scores if s < -0.3)
    if bullish_count >= 3 and score > 0:
        score = score * (1.0 + min(bullish_count * 0.08, 0.3))
        parts["Confluence Boost"] = min(bullish_count * 0.08, 0.3) * score
    elif bearish_count >= 3 and score < 0:
        score = score * (1.0 + min(bearish_count * 0.08, 0.3))
        parts["Confluence Boost"] = -min(bearish_count * 0.08, 0.3) * abs(score)
    else:
        parts["Confluence Boost"] = 0.0

    # Divergence override / warning
    rsi_div = detect_rsi_divergence(frame)
    macd_div = detect_macd_divergence(frame)
    if rsi_div == "bearish" or macd_div == "bearish":
        if score > 2.0:
            score = min(score, 1.5)
            bearish.append("Bearish divergence detected (RSI or MACD) — momentum is warning of a potential reversal")
    elif rsi_div == "bullish" or macd_div == "bullish":
        if score < -2.0:
            score = max(score, -1.5)
            bullish.append("Bullish divergence detected (RSI or MACD) — selling pressure may be exhausting")

    # Reasons
    if close > latest["sma_20"]:
        bullish.append("Price is above the 20-day SMA")
    else:
        bearish.append("Price is below the 20-day SMA")
    if close > latest["sma_50"]:
        bullish.append("Price is above the 50-day SMA")
    else:
        bearish.append("Price is below the 50-day SMA")
    if pd.notna(latest["sma_200"]):
        if close > latest["sma_200"]:
            bullish.append("Price is above the 200-day SMA")
        else:
            bearish.append("Price is below the 200-day SMA")
    if rsi_value >= 55:
        bullish.append(f"RSI is constructive at {rsi_value:.2f}")
    elif rsi_value <= 45:
        bearish.append(f"RSI is weak at {rsi_value:.2f}")
    if latest["macd"] > latest["macd_signal"]:
        bullish.append("MACD is above its signal line")
    else:
        bearish.append("MACD is below its signal line")
    if pd.notna(adx_value) and adx_value >= 25:
        if plus_di > minus_di:
            bullish.append(f"ADX confirms upward trend strength ({adx_value:.2f})")
        else:
            bearish.append(f"ADX confirms downward trend strength ({adx_value:.2f})")
    if bool(volume_analysis["volume_confirmation"]):
        bullish.append(f"Volume confirms the current move with relative volume at {float(volume_analysis['relative_volume']):.2f}x")
    elif float(volume_analysis["relative_volume"]) < 1.0:
        bearish.append(f"Price move lacks volume confirmation with relative volume at {float(volume_analysis['relative_volume']):.2f}x")
    if str(volume_analysis["accumulation_distribution_bias"]) == "Accumulation":
        bullish.append("Accumulation is visible in recent price-volume behavior")
    elif str(volume_analysis["accumulation_distribution_bias"]) == "Distribution":
        bearish.append("Distribution pressure is visible in recent price-volume behavior")

    return score, parts, bullish, bearish


def score_to_decision(score: float) -> Tuple[str, str]:
    if score >= 3.0:
        return "BUY", "High"
    if score >= 1.25:
        return "HOLD", "Medium"
    if score > -1.25:
        return "HOLD", "Low"
    if score > -3.0:
        return "SELL", "Medium"
    return "SELL", "High"

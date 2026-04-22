from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import APP_NAME
from .charts import save_price_report_chart, save_scenario_chart
from .cli_ui import print_badge, print_error, print_header, print_info, print_progress, print_success, prompt_yes_no, show_preview
from .forecast import build_forecasts
from .indicators import (
    annualized_volatility,
    classify_trend,
    compute_risk_metrics,
    compute_volume_analysis,
    compute_decision_score,
    compute_indicators,
    detect_market_regime,
    max_drawdown,
    percent_change,
    assess_momentum_health,
    score_to_decision,
)
from .inputs import collect_investor_profile
from .levels import compute_key_levels, compute_trendlines, fibonacci_levels, nearest_levels, pivot_points
from .loader import load_json_ohlcv, select_json_file
from .models import AnalysisResult, IndicatorReading, KeyLevel
from .narrative import build_narrative
from .patterns import detect_patterns, score_patterns
from .report_docx import build_docx_report
from .strategy import build_strategy


def _build_output_dir(base_dir: Path, ticker: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = base_dir / "outputs" / f"{ticker.lower()}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def _build_indicator_readings(result_indicators: dict, latest: pd.Series) -> list[IndicatorReading]:
    readings = []
    rsi_val = result_indicators.get("rsi_14", 50)
    rsi_sig = "bullish" if rsi_val > 55 else "bearish" if rsi_val < 45 else "neutral"
    readings.append(IndicatorReading("RSI (14)", rsi_val, rsi_sig, "Overbought above 70, oversold below 30. Mid-range means neutral."))

    macd_val = result_indicators.get("macd", 0)
    macd_sig = result_indicators.get("macd_signal", 0)
    macd_sig_str = "bullish" if macd_val > macd_sig else "bearish" if macd_val < macd_sig else "neutral"
    readings.append(IndicatorReading("MACD", macd_val, macd_sig_str, "Above signal line is bullish; below is bearish."))

    adx_val = result_indicators.get("adx_14", 0)
    adx_sig = "bullish" if adx_val >= 25 else "neutral"
    readings.append(IndicatorReading("ADX (14)", adx_val, adx_sig, "Above 25 means a strong trend exists. Below 20 is weak."))

    mfi_val = result_indicators.get("mfi_14", 50)
    mfi_sig = "bullish" if mfi_val > 55 else "bearish" if mfi_val < 45 else "neutral"
    readings.append(IndicatorReading("MFI (14)", mfi_val, mfi_sig, "Money Flow Index. Similar to RSI but includes volume."))

    bb_mid = result_indicators.get("bb_mid", 0)
    bb_sig = "bullish" if latest["close"] > bb_mid else "bearish"
    readings.append(IndicatorReading("Bollinger Mid", bb_mid, bb_sig, "Price above middle band is bullish; below is bearish."))

    stoch_k = result_indicators.get("stoch_k", 50)
    stoch_sig = "bullish" if stoch_k > 50 else "bearish" if stoch_k < 50 else "neutral"
    readings.append(IndicatorReading("Stochastic %K", stoch_k, stoch_sig, "Above 80 overbought, below 20 oversold."))

    cci = result_indicators.get("cci_20", 0)
    cci_sig = "bullish" if cci > 100 else "bearish" if cci < -100 else "neutral"
    readings.append(IndicatorReading("CCI (20)", cci, cci_sig, "Above +100 strong uptrend, below -100 strong downtrend."))

    williams = result_indicators.get("williams_r", -50)
    w_sig = "bullish" if williams > -50 else "bearish"
    readings.append(IndicatorReading("Williams %R", williams, w_sig, "Above -20 overbought, below -80 oversold."))

    roc = result_indicators.get("roc_12", 0)
    roc_sig = "bullish" if roc > 0 else "bearish" if roc < 0 else "neutral"
    readings.append(IndicatorReading("ROC (12)", roc, roc_sig, "Rate of Change. Positive means momentum is upward."))

    vwap = result_indicators.get("vwap", 0)
    vwap_sig = "bullish" if latest["close"] > vwap else "bearish"
    readings.append(IndicatorReading("VWAP", vwap, vwap_sig, "Volume Weighted Average Price. Above VWAP is bullish."))

    rel_vol = result_indicators.get("relative_volume", 1.0)
    vol_sig = "bullish" if rel_vol >= 1.2 else "bearish" if rel_vol < 0.8 else "neutral"
    readings.append(IndicatorReading("Relative Volume", rel_vol, vol_sig, "Above 1.2x means strong participation."))
    return readings


def _summary_text(result: AnalysisResult) -> str:
    lines = [
        APP_NAME,
        "=" * len(APP_NAME),
        f"Ticker: {result.ticker.upper()}",
        f"Decision: {result.decision} ({result.confidence})",
        f"Trend: {result.trend}",
        f"Regime: {result.regime}",
        f"Latest close: {result.latest_close:.2f}",
        f"Buy price: {result.investor_profile.buy_price:.2f}",
        f"Unrealized return: {result.strategy.unrealized_pl_pct:.2f}%",
        f"Sell zone: {result.strategy.sell_zone_low:.2f} - {result.strategy.sell_zone_high:.2f}",
        f"Stop loss: {result.strategy.stop_loss:.2f}",
        f"Invalidation: {result.strategy.invalidation:.2f}",
        f"Actionability: {result.strategy.actionability}",
        f"Realistic target: {result.strategy.realistic_target:.2f} ({result.strategy.realistic_profit_margin_current_pct:.2f}% from current)",
        f"Aggressive target: {result.strategy.aggressive_target:.2f} ({result.strategy.aggressive_profit_margin_current_pct:.2f}% from current)",
        f"Relative volume: {float(result.volume_analysis['relative_volume']):.2f}x",
        f"Volume trend: {result.volume_analysis['volume_trend']}",
        f"Volume confirmation: {result.volume_analysis['volume_confirmation']}",
        f"Accumulation/distribution: {result.volume_analysis['accumulation_distribution_bias']}",
        f"Situation: {result.narrative.situation_tag}",
        "",
        "Detected patterns",
    ]
    for pattern in result.detected_patterns[:5]:
        lines.append(
            f"- {pattern.name}: {pattern.state}, {pattern.bias}, realistic {pattern.realistic_target if pattern.realistic_target is not None else 'N/A'}, aggressive {pattern.aggressive_target if pattern.aggressive_target is not None else 'N/A'}"
        )
    lines.extend(["", "Forecasts"])
    for forecast in result.forecasts:
        lines.append(
            f"- {forecast.name}: bear {forecast.bearish.price:.2f} ({forecast.bearish.move_from_current_pct:.2f}%), "
            f"base {forecast.base.price:.2f} ({forecast.base.move_from_current_pct:.2f}%), "
            f"bull {forecast.bullish.price:.2f} ({forecast.bullish.move_from_current_pct:.2f}%)"
        )
        lines.extend(f"  · {driver}" for driver in forecast.drivers)
    lines.extend(["", "Action points"])
    lines.extend(f"- {item}" for item in result.strategy.action_points)
    lines.extend(["", "Narrative"])
    lines.append(result.narrative.executive)
    return "\n".join(lines)


def run_analysis(
    base_dir: Path,
    file_path: Optional[Path] = None,
    buy_price: Optional[float] = None,
    quantity: Optional[int] = None,
    risk_tolerance: Optional[str] = None,
    interactive: bool = True,
) -> AnalysisResult:
    print_header(APP_NAME)

    file_path = file_path or select_json_file()
    if file_path is None:
        raise ValueError("No JSON file selected.")
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    investor = collect_investor_profile(
        buy_price=buy_price,
        quantity=quantity,
        risk_tolerance=risk_tolerance,
    )

    print_progress(1, 6, "Loading data...")
    frame = load_json_ohlcv(file_path)
    print_progress(2, 6, "Computing indicators...")
    frame = compute_indicators(frame)
    volume_analysis = compute_volume_analysis(frame)
    print_progress(3, 6, "Detecting patterns...")
    detected_patterns = detect_patterns(frame, volume_analysis)
    pattern_score, pattern_bullish, pattern_bearish, primary_pattern = score_patterns(detected_patterns)

    latest = frame.iloc[-1]
    prev_20 = frame.iloc[-21] if len(frame) > 21 else frame.iloc[0]
    prev_60 = frame.iloc[-61] if len(frame) > 61 else frame.iloc[0]
    prev_120 = frame.iloc[-121] if len(frame) > 121 else frame.iloc[0]

    print_progress(4, 6, "Scoring and forecasting...")
    score, parts, bullish, bearish = compute_decision_score(frame, volume_analysis=volume_analysis)
    parts["Pattern"] = pattern_score
    score += pattern_score
    bullish.extend(pattern_bullish)
    bearish.extend(pattern_bearish)
    decision, confidence = score_to_decision(score)
    trend = classify_trend(latest)
    regime = detect_market_regime(frame)

    pivots = pivot_points(frame)
    fibs = fibonacci_levels(frame["close"])
    supports, resistances = nearest_levels(float(latest["close"]), pivots, fibs)
    key_supports, key_resistances = compute_key_levels(frame, float(latest["close"]))
    trendlines = compute_trendlines(frame)

    current_price = float(latest["close"])
    vol = annualized_volatility(frame["returns"])
    atr_pct = float(latest["atr_14"] / current_price * 100) if current_price else float("nan")
    performance = {
        "change_20_sessions_pct": percent_change(float(prev_20["close"]), current_price),
        "change_60_sessions_pct": percent_change(float(prev_60["close"]), current_price),
        "change_120_sessions_pct": percent_change(float(prev_120["close"]), current_price),
    }
    recent_swing_range = float(frame["high"].iloc[-20:].max() - frame["low"].iloc[-20:].min())
    risk_metrics = compute_risk_metrics(frame)
    momentum_health = assess_momentum_health(frame)

    print_progress(5, 6, "Building forecasts and strategy...")
    forecasts = build_forecasts(
        frame=frame,
        current_price=current_price,
        buy_price=investor.buy_price,
        score=score,
        trend=trend,
        regime=regime,
        volume_analysis=volume_analysis,
        primary_pattern=primary_pattern,
    )
    strategy = build_strategy(
        current_price=current_price,
        investor=investor,
        supports=supports,
        resistances=resistances,
        atr_value=float(latest["atr_14"]),
        score=score,
        decision=decision,
        confidence=confidence,
        trend=trend,
        regime=regime,
        trendlines=trendlines,
        fibonacci_levels=fibs,
        recent_swing_range=recent_swing_range,
        volume_analysis=volume_analysis,
        primary_pattern=primary_pattern,
    )

    narrative = build_narrative(
        decision=decision,
        confidence=confidence,
        score=score,
        trend=trend,
        regime=regime,
        volume_analysis=volume_analysis,
        momentum_health=momentum_health,
        latest_close=current_price,
        sma_20=float(latest["sma_20"]),
        sma_50=float(latest["sma_50"]),
        supports=key_supports,
        resistances=key_resistances,
        stop_loss=strategy.stop_loss,
        risk_heat=risk_metrics.risk_heat,
        expected_move=risk_metrics.expected_move_5d_pct,
    )

    print_progress(6, 6, "Generating report...")
    output_dir = _build_output_dir(base_dir, file_path.stem)

    indicator_readings = _build_indicator_readings({
        "rsi_14": float(latest["rsi_14"]),
        "macd": float(latest["macd"]),
        "macd_signal": float(latest["macd_signal"]),
        "adx_14": float(latest["adx_14"]),
        "mfi_14": float(latest["mfi_14"]),
        "sma_20": float(latest["sma_20"]),
        "sma_50": float(latest["sma_50"]),
        "sma_200": float(latest["sma_200"]) if not np.isnan(latest["sma_200"]) else float("nan"),
        "volume_sma_20": float(latest["volume_sma_20"]) if not np.isnan(latest["volume_sma_20"]) else float(latest["volume"]),
        "relative_volume": float(latest["relative_volume"]) if not np.isnan(latest["relative_volume"]) else 1.0,
        "bb_mid": float(latest["bb_mid"]),
        "stoch_k": float(latest["stoch_k"]),
        "cci_20": float(latest["cci_20"]),
        "williams_r": float(latest["williams_r"]),
        "roc_12": float(latest["roc_12"]),
        "vwap": float(latest["vwap"]),
    }, latest)

    result = AnalysisResult(
        ticker=file_path.stem,
        input_file=file_path,
        output_dir=output_dir,
        latest_close=current_price,
        decision=decision,
        confidence=confidence,
        score=score,
        trend=trend,
        regime=regime,
        indicators={
            "rsi_14": float(latest["rsi_14"]),
            "macd": float(latest["macd"]),
            "macd_signal": float(latest["macd_signal"]),
            "adx_14": float(latest["adx_14"]),
            "mfi_14": float(latest["mfi_14"]),
            "sma_20": float(latest["sma_20"]),
            "sma_50": float(latest["sma_50"]),
            "sma_200": float(latest["sma_200"]) if not np.isnan(latest["sma_200"]) else float("nan"),
            "volume_sma_20": float(latest["volume_sma_20"]) if not np.isnan(latest["volume_sma_20"]) else float(latest["volume"]),
            "relative_volume": float(latest["relative_volume"]) if not np.isnan(latest["relative_volume"]) else 1.0,
        },
        indicator_readings=indicator_readings,
        indicator_breakdown=parts,
        bullish_factors=bullish,
        bearish_factors=bearish,
        supports=key_supports,
        resistances=key_resistances,
        fibonacci_levels=fibs,
        pivot_levels=pivots,
        trendlines=trendlines,
        performance=performance,
        risk_metrics=risk_metrics,
        momentum_health=momentum_health,
        volume_analysis=volume_analysis,
        detected_patterns=detected_patterns,
        pattern_score=pattern_score,
        investor_profile=investor,
        forecasts=forecasts,
        strategy=strategy,
        narrative=narrative,
    )

    result.charts.price_chart = save_price_report_chart(
        frame=frame,
        output_dir=output_dir,
        ticker=result.ticker,
        fibonacci=fibs,
        trendlines=trendlines,
        supports=supports,
        resistances=resistances,
        detected_patterns=detected_patterns,
    )
    result.charts.scenario_chart = save_scenario_chart(forecasts, output_dir, result.ticker)

    result.summary_text = _summary_text(result)
    result.summary_path = output_dir / "summary.txt"
    result.summary_path.write_text(result.summary_text, encoding="utf-8")

    if interactive:
        show_preview(result)
        if prompt_yes_no("Generate full DOCX report?", default=True):
            result.docx_path = build_docx_report(result)
            print_success(f"Report saved: {result.docx_path}")
        else:
            print_info("Skipped DOCX generation.")
    else:
        result.docx_path = build_docx_report(result)

    result.json_path = output_dir / "analysis.json"
    result.json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    return result

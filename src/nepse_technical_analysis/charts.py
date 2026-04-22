from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from .models import ForecastHorizon, PatternSignal

PRICE_COLOR = "#1e3a5f"
SMA20_COLOR = "#059669"
SMA50_COLOR = "#d97706"
SMA200_COLOR = "#7c3aed"
SUPPORT_COLOR = "#0f766e"
RESISTANCE_COLOR = "#dc2626"
FIB_COLOR = "#94a3b8"
TREND_SUPPORT_COLOR = "#14b8a6"
TREND_RESISTANCE_COLOR = "#ef4444"
VOLUME_UP_COLOR = "#059669"
VOLUME_DOWN_COLOR = "#dc2626"
VOLUME_AVG_COLOR = "#2563eb"
RSI_COLOR = "#1e3a5f"
MACD_COLOR = "#7c3aed"
SIGNAL_COLOR = "#d97706"
MACD_POSITIVE_COLOR = "#60a5fa"
MACD_NEGATIVE_COLOR = "#fda4af"
ICHIMOKU_TENKAN = "#2563eb"
ICHIMOKU_KIJUN = "#dc2626"
ICHIMOKU_CLOUD_A = "#22c55e"
ICHIMOKU_CLOUD_B = "#ef4444"
SCENARIO_BEAR_COLOR = "#dc2626"
SCENARIO_BASE_COLOR = "#d97706"
SCENARIO_BULL_COLOR = "#059669"


def _format_axes(axes: List[plt.Axes]) -> None:
    for axis in axes:
        axis.set_facecolor("white")
        axis.grid(True, color="#d4d4d8", alpha=0.35, linewidth=0.6)
        for spine in axis.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(0.8)


def save_price_report_chart(
    frame: pd.DataFrame,
    output_dir: Path,
    ticker: str,
    fibonacci: dict,
    trendlines: dict,
    supports: List,
    resistances: List,
    detected_patterns: List[PatternSignal],
) -> Path:
    output = output_dir / f"{ticker.lower()}_price_report.png"
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13, 13),
        sharex=True,
        gridspec_kw={"height_ratios": [3.5, 1.0, 1.2, 1.2]},
    )
    price_ax, volume_ax, rsi_ax, macd_ax = axes
    _format_axes(list(axes))

    recent = frame.tail(140).copy()
    x = recent["timestamp"]
    date_positions = np.arange(len(recent))

    # Candlesticks
    candle_width = 0.55
    for idx, (_, row) in enumerate(recent.iterrows()):
        color = VOLUME_UP_COLOR if row["close"] >= row["open"] else VOLUME_DOWN_COLOR
        price_ax.vlines(date_positions[idx], row["low"], row["high"], color=color, linewidth=1.0, alpha=0.9)
        body_low = min(row["open"], row["close"])
        body_height = max(abs(row["close"] - row["open"]), 0.4)
        price_ax.add_patch(
            Rectangle(
                (date_positions[idx] - candle_width / 2, body_low),
                candle_width,
                body_height,
                facecolor=color,
                edgecolor=color,
                alpha=0.55,
            )
        )

    # Price overlays
    price_ax.plot(date_positions, recent["close"], color=PRICE_COLOR, linewidth=1.1, alpha=0.8, label="Close")
    price_ax.plot(date_positions, recent["sma_20"], color=SMA20_COLOR, linewidth=1.15, linestyle="-", label="SMA 20")
    price_ax.plot(date_positions, recent["sma_50"], color=SMA50_COLOR, linewidth=1.15, linestyle="--", label="SMA 50")
    if recent["sma_200"].notna().any():
        price_ax.plot(date_positions, recent["sma_200"], color=SMA200_COLOR, linewidth=1.15, linestyle=":", label="SMA 200")

    # Ichimoku Cloud
    if "tenkan" in recent and "kijun" in recent and "senkou_a" in recent and "senkou_b" in recent:
        price_ax.plot(date_positions, recent["tenkan"], color=ICHIMOKU_TENKAN, linewidth=0.9, alpha=0.7, label="Tenkan")
        price_ax.plot(date_positions, recent["kijun"], color=ICHIMOKU_KIJUN, linewidth=0.9, alpha=0.7, label="Kijun")
        cloud_a = recent["senkou_a"].to_numpy()
        cloud_b = recent["senkou_b"].to_numpy()
        valid = ~(np.isnan(cloud_a) | np.isnan(cloud_b))
        price_ax.fill_between(date_positions[valid], cloud_a[valid], cloud_b[valid],
                              where=cloud_a[valid] >= cloud_b[valid], color=ICHIMOKU_CLOUD_A, alpha=0.12)
        price_ax.fill_between(date_positions[valid], cloud_a[valid], cloud_b[valid],
                              where=cloud_a[valid] < cloud_b[valid], color=ICHIMOKU_CLOUD_B, alpha=0.12)

    # Fibonacci levels
    for label, level in fibonacci.items():
        if label in {"swing_high", "swing_low"}:
            continue
        price_ax.axhline(level, color=FIB_COLOR, linestyle=":", linewidth=0.8, alpha=0.85)
        price_ax.text(date_positions[1], level, f" Fib {label}", fontsize=7, color="#475569", va="bottom")

    # Supports / Resistances
    for support in supports[:2]:
        s_price = support.price if hasattr(support, "price") else support
        price_ax.axhline(s_price, color=SUPPORT_COLOR, linestyle="--", linewidth=0.9, alpha=0.95)
    for resistance in resistances[:2]:
        r_price = resistance.price if hasattr(resistance, "price") else resistance
        price_ax.axhline(r_price, color=RESISTANCE_COLOR, linestyle="-.", linewidth=0.9, alpha=0.95)

    # Trendlines
    support_line = np.linspace(trendlines["support_now"] - trendlines["close_slope"] * (len(recent) - 1), trendlines["support_now"], len(recent))
    resistance_line = np.linspace(trendlines["resistance_now"] - trendlines["close_slope"] * (len(recent) - 1), trendlines["resistance_now"], len(recent))
    price_ax.plot(date_positions, support_line, color=TREND_SUPPORT_COLOR, linewidth=1.0, label="Trend Support")
    price_ax.plot(date_positions, resistance_line, color=TREND_RESISTANCE_COLOR, linewidth=1.0, label="Trend Resistance")

    # Pattern overlays
    for pattern in detected_patterns[:4]:
        if pattern.start_index is None or pattern.end_index is None:
            continue
        recent_start = max(0, len(frame) - len(recent))
        if pattern.end_index < recent_start:
            continue
        start_pos = max(pattern.start_index - recent_start, 0)
        end_pos = min(pattern.end_index - recent_start, len(recent) - 1)
        ann_y = pattern.breakout_level or pattern.realistic_target or recent["close"].iloc[end_pos]
        color = SCENARIO_BULL_COLOR if pattern.bias == "bullish" else SCENARIO_BEAR_COLOR if pattern.bias == "bearish" else SIGNAL_COLOR
        price_ax.axvspan(start_pos, end_pos, color=color, alpha=0.06)
        if pattern.breakout_level is not None:
            price_ax.hlines(pattern.breakout_level, start_pos, end_pos, colors=color, linestyles="--", linewidth=1.0)
        if pattern.realistic_target is not None:
            price_ax.hlines(pattern.realistic_target, end_pos - 2, len(recent) - 1, colors=color, linestyles=":", linewidth=0.9)
        price_ax.text(end_pos, ann_y, pattern.name, fontsize=8, color=color, va="bottom", ha="left")

    price_ax.set_title(f"{ticker.upper()} Price Structure", fontname="Cambria", fontsize=16)
    price_ax.set_ylabel("Price")
    price_ax.legend(loc="upper left", ncol=4, fontsize=7, frameon=False)

    # Volume panel with profile hint
    volume_colors = np.where(recent["close"].diff().fillna(0) >= 0, VOLUME_UP_COLOR, VOLUME_DOWN_COLOR)
    volume_ax.bar(date_positions, recent["volume"], width=0.65, color=volume_colors, alpha=0.75)
    if "volume_sma_20" in recent:
        volume_ax.plot(date_positions, recent["volume_sma_20"], color=VOLUME_AVG_COLOR, linewidth=1.2, linestyle="--", label="Vol SMA 20")
    volume_ax.set_title("Volume", fontname="Cambria", fontsize=11)
    volume_ax.set_ylabel("Vol")
    volume_ax.legend(frameon=False, fontsize=7, loc="upper left")

    # RSI panel
    rsi_ax.plot(date_positions, recent["rsi_14"], color=RSI_COLOR, linewidth=1.1, label="RSI 14")
    rsi_ax.axhline(70, color="#94a3b8", linestyle="--", linewidth=0.8)
    rsi_ax.axhline(50, color="#94a3b8", linestyle="-", linewidth=0.6, alpha=0.5)
    rsi_ax.axhline(30, color="#94a3b8", linestyle="--", linewidth=0.8)
    rsi_ax.fill_between(date_positions, recent["rsi_14"], 70, where=(recent["rsi_14"] > 70), color=SCENARIO_BEAR_COLOR, alpha=0.15)
    rsi_ax.fill_between(date_positions, recent["rsi_14"], 30, where=(recent["rsi_14"] < 30), color=SCENARIO_BULL_COLOR, alpha=0.15)
    rsi_ax.set_title("RSI Momentum", fontname="Cambria", fontsize=11)
    rsi_ax.set_ylabel("RSI")
    rsi_ax.legend(frameon=False, fontsize=7, loc="upper left")

    # MACD panel
    macd_ax.plot(date_positions, recent["macd"], color=MACD_COLOR, linewidth=1.0, label="MACD")
    macd_ax.plot(date_positions, recent["macd_signal"], color=SIGNAL_COLOR, linewidth=0.95, linestyle="--", label="Signal")
    histogram_colors = np.where(recent["macd_hist"] >= 0, MACD_POSITIVE_COLOR, MACD_NEGATIVE_COLOR)
    macd_ax.bar(date_positions, recent["macd_hist"], color=histogram_colors, width=0.65, alpha=0.5)
    macd_ax.axhline(0, color="#94a3b8", linewidth=0.6)
    macd_ax.set_title("MACD", fontname="Cambria", fontsize=11)
    macd_ax.set_ylabel("MACD")
    macd_ax.legend(frameon=False, fontsize=7, loc="upper left")

    ticks = np.linspace(0, len(recent) - 1, min(8, len(recent)), dtype=int)
    macd_ax.set_xticks(ticks)
    macd_ax.set_xticklabels([recent["timestamp"].iloc[idx].strftime("%Y-%m-%d") for idx in ticks], rotation=30, ha="right", fontsize=8)

    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output


def save_scenario_chart(forecasts: List[ForecastHorizon], output_dir: Path, ticker: str) -> Path:
    output = output_dir / f"{ticker.lower()}_scenario_chart.png"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    _format_axes([ax])

    horizon_positions = np.arange(len(forecasts))
    width = 0.22
    bear = [item.bearish.price for item in forecasts]
    base = [item.base.price for item in forecasts]
    bull = [item.bullish.price for item in forecasts]

    ax.bar(horizon_positions - width, bear, width=width, color=SCENARIO_BEAR_COLOR, label="Bearish")
    ax.bar(horizon_positions, base, width=width, color=SCENARIO_BASE_COLOR, label="Base")
    ax.bar(horizon_positions + width, bull, width=width, color=SCENARIO_BULL_COLOR, label="Bullish")

    for idx, forecast in enumerate(forecasts):
        ax.text(idx - width, bear[idx], f"{forecast.bearish.move_from_current_pct:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.text(idx, base[idx], f"{forecast.base.move_from_current_pct:.1f}%", ha="center", va="bottom", fontsize=8, color="white")
        ax.text(idx + width, bull[idx], f"{forecast.bullish.move_from_current_pct:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(horizon_positions)
    ax.set_xticklabels([item.name for item in forecasts], fontname="Cambria")
    ax.set_ylabel("Projected Price")
    ax.set_title(f"{ticker.upper()} Scenario Forecast", fontname="Cambria", fontsize=16)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output

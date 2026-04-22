from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .models import KeyLevel


def pivot_points(frame: pd.DataFrame) -> Dict[str, float]:
    last = frame.iloc[-1]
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
    return {"pivot": pivot, "r1": r1, "r2": r2, "r3": r3, "s1": s1, "s2": s2, "s3": s3}


def fibonacci_levels(close: pd.Series, lookback: int = 120) -> Dict[str, float]:
    recent = close.iloc[-lookback:] if len(close) >= lookback else close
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


def nearest_levels(close: float, pivots: Dict[str, float], fibs: Dict[str, float]) -> Tuple[List[float], List[float]]:
    merged = {**pivots, **fibs}
    supports = sorted(
        {value for value in merged.values() if isinstance(value, (int, float)) and value < close},
        reverse=True,
    )[:4]
    resistances = sorted(
        {value for value in merged.values() if isinstance(value, (int, float)) and value > close}
    )[:4]
    return supports, resistances


def compute_trendlines(frame: pd.DataFrame, window: int = 60) -> Dict[str, float]:
    recent = frame.tail(window).reset_index(drop=True)
    x = np.arange(len(recent), dtype=float)
    close_slope, close_intercept = np.polyfit(x, recent["close"].to_numpy(dtype=float), 1)
    high_slope, high_intercept = np.polyfit(x, recent["high"].to_numpy(dtype=float), 1)
    low_slope, low_intercept = np.polyfit(x, recent["low"].to_numpy(dtype=float), 1)
    current_index = float(len(recent) - 1)
    return {
        "close_slope": float(close_slope),
        "support_now": float(low_slope * current_index + low_intercept),
        "resistance_now": float(high_slope * current_index + high_intercept),
        "midline_now": float(close_slope * current_index + close_intercept),
    }


# ----------------------------- SWING DETECTION & CLUSTERING ----------------------------- #


def _find_swing_points(frame: pd.DataFrame, window: int = 3) -> Tuple[List[int], List[int]]:
    """Find swing highs and lows using n-bar fractals."""
    highs: List[int] = []
    lows: List[int] = []
    for i in range(window, len(frame) - window):
        high_slice = frame["high"].iloc[i - window:i + window + 1]
        low_slice = frame["low"].iloc[i - window:i + window + 1]
        if frame["high"].iloc[i] == high_slice.max():
            highs.append(i)
        if frame["low"].iloc[i] == low_slice.min():
            lows.append(i)
    return highs, lows


def _one_d_kmeans(values: np.ndarray, k: int = 4, max_iter: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Simple 1D K-Means clustering for support/resistance levels."""
    if len(values) < k:
        return values, np.ones(len(values))
    # Initialize centroids from sorted values spread evenly
    sorted_vals = np.sort(values)
    step = len(sorted_vals) // k
    centroids = sorted_vals[step // 2::step][:k].astype(float)

    for _ in range(max_iter):
        distances = np.abs(values[:, np.newaxis] - centroids)
        labels = np.argmin(distances, axis=1)
        new_centroids = np.array([values[labels == j].mean() if np.any(labels == j) else centroids[j] for j in range(k)])
        if np.allclose(centroids, new_centroids, atol=1e-4):
            break
        centroids = new_centroids
    return centroids, labels


def _volume_nodes(frame: pd.DataFrame, bins: int = 30) -> Dict[float, float]:
    """Identify price levels with highest historical volume using histogram."""
    prices = frame["close"].to_numpy(dtype=float)
    volumes = frame["volume"].to_numpy(dtype=float)
    hist, bin_edges = np.histogram(prices, bins=bins, weights=volumes)
    nodes: Dict[float, float] = {}
    for i in range(len(hist)):
        level = (bin_edges[i] + bin_edges[i + 1]) / 2.0
        nodes[level] = float(hist[i])
    return nodes


def compute_key_levels(frame: pd.DataFrame, current_price: float) -> Tuple[List[KeyLevel], List[KeyLevel]]:
    """Compute clustered support and resistance levels with strength ratings."""
    highs, lows = _find_swing_points(frame, window=3)
    high_prices = frame["high"].iloc[highs].to_numpy(dtype=float)
    low_prices = frame["low"].iloc[lows].to_numpy(dtype=float)

    # Cluster swing highs (resistances)
    resistance_centroids, _ = _one_d_kmeans(high_prices, k=min(4, len(high_prices)))
    # Cluster swing lows (supports)
    support_centroids, _ = _one_d_kmeans(low_prices, k=min(4, len(low_prices)))

    # Volume nodes for validation
    vol_nodes = _volume_nodes(frame)
    node_prices = np.array(list(vol_nodes.keys()))
    node_volumes = np.array(list(vol_nodes.values()))
    top_volume_nodes = node_prices[np.argsort(node_volumes)[-5:]]

    supports: List[KeyLevel] = []
    resistances: List[KeyLevel] = []

    for price in support_centroids:
        if price >= current_price:
            continue
        dist = abs(current_price - price) / current_price * 100
        # Strength based on proximity to volume node
        near_volume_node = any(abs(price - node) / current_price * 100 < 1.5 for node in top_volume_nodes)
        near_fib = False  # Will be checked outside
        if near_volume_node:
            strength = "Strong"
        elif dist < 3:
            strength = "Moderate"
        else:
            strength = "Weak"
        supports.append(KeyLevel(price=round(float(price), 2), strength=strength, level_type="Cluster", distance_pct=round(dist, 2)))

    for price in resistance_centroids:
        if price <= current_price:
            continue
        dist = abs(price - current_price) / current_price * 100
        near_volume_node = any(abs(price - node) / current_price * 100 < 1.5 for node in top_volume_nodes)
        if near_volume_node:
            strength = "Strong"
        elif dist < 3:
            strength = "Moderate"
        else:
            strength = "Weak"
        resistances.append(KeyLevel(price=round(float(price), 2), strength=strength, level_type="Cluster", distance_pct=round(dist, 2)))

    # Sort and filter
    supports = sorted(supports, key=lambda x: x.price, reverse=True)[:4]
    resistances = sorted(resistances, key=lambda x: x.price)[:4]
    return supports, resistances

from __future__ import annotations

from typing import Dict, List, Optional

from .models import MomentumHealth, NarrativeSections


# ----------------------------- SITUATION DETECTION ----------------------------- #


def detect_situation(
    decision: str,
    confidence: str,
    score: float,
    trend: str,
    regime: str,
    volume_analysis: Dict[str, float | str | bool],
    momentum_health: MomentumHealth,
    latest_close: float,
    sma_20: float,
    sma_50: float,
    supports: List[float],
    resistances: List[float],
) -> str:
    """Detect one of 16 distinct market situations based on all available data."""
    relative_vol = float(volume_analysis.get("relative_volume", 1.0))
    vol_confirmed = bool(volume_analysis.get("volume_confirmation", False))
    acc_dist = str(volume_analysis.get("accumulation_distribution_bias", "Mixed"))
    adx_strong = "Strong" in trend or "Moderate" in trend
    near_support = any(abs(latest_close - s) / latest_close * 100 < 1.5 for s in supports[:2])
    near_resistance = any(abs(latest_close - r) / latest_close * 100 < 1.5 for r in resistances[:2])
    above_ma = latest_close > sma_20 and latest_close > sma_50
    below_ma = latest_close < sma_20 and latest_close < sma_50
    divergence = momentum_health.rsi_divergence is not None or momentum_health.macd_divergence is not None
    peaking = momentum_health.classification == "Peaking"

    # Strong breakout with volume
    if above_ma and vol_confirmed and relative_vol >= 1.5 and score > 2.5:
        return "Strong Breakout With Volume"
    # Weak rally without volume
    if above_ma and relative_vol < 0.9 and score > 0.5:
        return "Weak Rally Without Volume"
    # Distribution phase
    if acc_dist == "Distribution" and below_ma and score < -0.5:
        return "Distribution Phase"
    # Accumulation phase
    if acc_dist == "Accumulation" and near_support and score > -0.5 and score < 1.5:
        return "Accumulation Phase"
    # Trend continuation
    if adx_strong and above_ma and not divergence and score > 1.5:
        return "Trend Continuation"
    # Potential bullish reversal
    if near_support and (momentum_health.rsi_divergence == "bullish" or momentum_health.macd_divergence == "bullish") and score > -1.0:
        return "Potential Bullish Reversal"
    # Potential bearish reversal
    if near_resistance and (momentum_health.rsi_divergence == "bearish" or momentum_health.macd_divergence == "bearish") and score < 1.0:
        return "Potential Bearish Reversal"
    # High volatility chop
    if regime == "Volatile Chop":
        return "High Volatility Chop"
    # Quiet consolidation
    if regime == "Range-Bound" or regime == "Quiet Accumulation":
        return "Quiet Consolidation"
    # False breakout
    if near_resistance and below_ma and relative_vol < 1.0 and score < 0.5:
        return "False Breakout"
    # Support test
    if near_support and score > -1.0:
        return "Support Test"
    # Resistance test
    if near_resistance and score < 1.0:
        return "Resistance Test"
    # Momentum exhaustion
    if peaking and above_ma:
        return "Momentum Exhaustion"
    # Healthy pullback
    if above_ma and latest_close < sma_20 and score > 0.5:
        return "Healthy Pullback"
    # Dead cat bounce
    if below_ma and score > -0.5 and score < 0.5 and relative_vol < 1.0:
        return "Dead Cat Bounce"
    # Bear trap / bull trap
    if near_support and below_ma and vol_confirmed and score < -0.5:
        return "Bear Trap"
    if near_resistance and above_ma and vol_confirmed and score > 0.5:
        return "Bull Trap"

    return "Mixed Signals"


# ----------------------------- VOCABULARY MAPPING ----------------------------- #


_SITUATION_VOCABULARY: Dict[str, Dict[str, str]] = {
    "Strong Breakout With Volume": {
        "opening": "The stock is breaking out with real force.",
        "verb": "charging",
        "actor": "buyers are in complete control",
        "urgency": "act decisively",
        "tone": "confident and decisive",
    },
    "Weak Rally Without Volume": {
        "opening": "The stock is drifting higher, but there is a problem.",
        "verb": "crawling",
        "actor": "buyers are hesitant and running out of energy",
        "urgency": "watch carefully",
        "tone": "cautious and skeptical",
    },
    "Distribution Phase": {
        "opening": "Something subtle but important is happening beneath the surface.",
        "verb": "quietly selling",
        "actor": "smart money is distributing shares to eager retail buyers",
        "urgency": "protect your position",
        "tone": "warning and alert",
    },
    "Accumulation Phase": {
        "opening": "The stock is quietly building a foundation.",
        "verb": "accumulating",
        "actor": "patient hands are soaking up supply",
        "urgency": "be patient",
        "tone": "patient and observant",
    },
    "Trend Continuation": {
        "opening": "The trend is your friend, and it is still pointing higher.",
        "verb": "marching",
        "actor": "the trend has strong sponsorship",
        "urgency": "ride the wave",
        "tone": "confident and steady",
    },
    "Potential Bullish Reversal": {
        "opening": "The selling may finally be exhausting itself.",
        "verb": "turning",
        "actor": "bulls are starting to fight back",
        "urgency": "watch for confirmation",
        "tone": "hopeful but careful",
    },
    "Potential Bearish Reversal": {
        "opening": "The rally is showing cracks that should not be ignored.",
        "verb": "cracking",
        "actor": "sellers are waking up",
        "urgency": "take profits or tighten stops",
        "tone": "alert and defensive",
    },
    "High Volatility Chop": {
        "opening": "The stock is in a blender — sharp moves, no direction.",
        "verb": "chopping",
        "actor": "neither side has control",
        "urgency": "stay on the sidelines",
        "tone": "frustrated and neutral",
    },
    "Quiet Consolidation": {
        "opening": "Nothing dramatic is happening, and that can be good.",
        "verb": "basing",
        "actor": "both sides are taking a breather",
        "urgency": "wait for the breakout",
        "tone": "calm and patient",
    },
    "False Breakout": {
        "opening": "The breakout was a head fake — a classic trap.",
        "verb": "trapping",
        "actor": "smart money baited the breakout buyers",
        "urgency": "cut losses quickly",
        "tone": "frustrated and urgent",
    },
    "Support Test": {
        "opening": "The stock is walking a tightrope at support.",
        "verb": "testing",
        "actor": "buyers must step in here or the floor falls away",
        "urgency": "watch the next few sessions closely",
        "tone": "tense and watchful",
    },
    "Resistance Test": {
        "opening": "The stock is knocking on the ceiling.",
        "verb": "challenging",
        "actor": "sellers are defending this level fiercely",
        "urgency": "watch for a breakout or rejection",
        "tone": "tense and expectant",
    },
    "Momentum Exhaustion": {
        "opening": "The engine is red-lining and may overheat.",
        "verb": "overheating",
        "actor": "buyers are pushing too hard, too fast",
        "urgency": "take some profits off the table",
        "tone": "worried and cautious",
    },
    "Healthy Pullback": {
        "opening": "The stock is taking a well-deserved breath.",
        "verb": "pulling back",
        "actor": "profit-taking is normal and healthy",
        "urgency": "look for re-entry points",
        "tone": "calm and opportunistic",
    },
    "Dead Cat Bounce": {
        "opening": "Be careful here — this bounce may have no legs.",
        "verb": "bouncing weakly",
        "actor": "sellers are just taking a breath before the next push down",
        "urgency": "do not chase",
        "tone": "warning and skeptical",
    },
    "Bear Trap": {
        "opening": "The breakdown below support was a fake-out.",
        "verb": "trapping bears",
        "actor": "smart money shook out the weak holders",
        "urgency": "prepare for a reversal",
        "tone": "alert and excited",
    },
    "Bull Trap": {
        "opening": "The breakout above resistance was a fake-out.",
        "verb": "trapping bulls",
        "actor": "smart money lured in breakout buyers before reversing",
        "urgency": "cut losses or reverse",
        "tone": "alert and defensive",
    },
    "Mixed Signals": {
        "opening": "The picture is cloudy with conflicting signals.",
        "verb": "wandering",
        "actor": "neither bulls nor bears have a clear edge",
        "urgency": "wait for clarity",
        "tone": "neutral and patient",
    },
}


# ----------------------------- NARRATIVE GENERATOR ----------------------------- #


def _build_executive(
    situation: str,
    vocab: Dict[str, str],
    decision: str,
    confidence: str,
    trend: str,
    regime: str,
    latest_close: float,
    score: float,
) -> str:
    lines = [
        f"{vocab['opening']}",
        f"The overall technical picture suggests a {decision} bias with {confidence.lower()} confidence.",
        f"The stock is in a {trend.lower()} within a {regime.lower()} market regime.",
    ]
    if score >= 2.5:
        lines.append("Multiple indicators are aligning in the same direction, creating a powerful confluence signal.")
    elif score <= -2.5:
        lines.append("Multiple indicators are aligning to the downside, creating a powerful confluence signal.")
    elif abs(score) < 1.0:
        lines.append("Indicators are mixed and sending conflicting messages, which makes the setup uncertain.")
    return " ".join(lines)


def _build_what_is_happening(
    situation: str,
    vocab: Dict[str, str],
    momentum_health: MomentumHealth,
    volume_analysis: Dict[str, float | str | bool],
    latest_close: float,
    sma_20: float,
    sma_50: float,
) -> str:
    parts = [f"Right now, the stock is {vocab['verb']}.", vocab["actor"] + "."]
    parts.append(momentum_health.description)
    rel_vol = float(volume_analysis.get("relative_volume", 1.0))
    vol_trend = str(volume_analysis.get("volume_trend", "Flat"))
    if rel_vol >= 1.5:
        parts.append(f"Volume is surging at {rel_vol:.2f}x average, which gives the move credibility.")
    elif rel_vol < 0.8:
        parts.append(f"Volume is thin at {rel_vol:.2f}x average, which raises doubts about the move's staying power.")
    else:
        parts.append(f"Volume is near normal at {rel_vol:.2f}x average.")
    if latest_close > sma_20 and latest_close > sma_50:
        parts.append("Price is above both key moving averages, which is a bullish structural sign.")
    elif latest_close < sma_20 and latest_close < sma_50:
        parts.append("Price is below both key moving averages, which is a bearish structural sign.")
    else:
        parts.append("Price is caught between moving averages, showing structural indecision.")
    return " ".join(parts)


def _build_what_could_happen_next(
    situation: str,
    vocab: Dict[str, str],
    decision: str,
    supports: List[float],
    resistances: List[float],
    latest_close: float,
    expected_move: float,
) -> str:
    parts = []
    if decision == "BUY":
        parts.append("In the bullish scenario, the stock continues to build on its current strength.")
        if resistances:
            parts.append(f"The first real test is resistance near {resistances[0]:.2f}.")
        parts.append(f"A realistic bullish target could see a move of about {expected_move:.1f}% over the coming sessions.")
        parts.append("In the bearish scenario, support fails and the stock revisits lower levels.")
    elif decision == "SELL":
        parts.append("In the bearish scenario, selling pressure intensifies and the stock breaks key support.")
        if supports:
            parts.append(f"If support near {supports[0]:.2f} gives way, the next leg down could accelerate.")
        parts.append("In the bullish scenario, the stock finds buyers at a key level and stages a recovery.")
    else:
        parts.append("The most likely scenario is continued sideways action until one side takes control.")
        if supports and resistances:
            parts.append(f"Watch the range between support near {supports[0]:.2f} and resistance near {resistances[0]:.2f}.")
    return " ".join(parts)


def _build_what_to_watch(
    situation: str,
    supports: List[float],
    resistances: List[float],
    momentum_health: MomentumHealth,
    volume_analysis: Dict[str, float | str | bool],
) -> str:
    parts = ["Here is what you should keep a close eye on:"]
    if supports:
        parts.append(f"Support at {supports[0]:.2f} — a decisive close below this level changes the picture.")
    if resistances:
        parts.append(f"Resistance at {resistances[0]:.2f} — a decisive break above this opens the door to higher prices.")
    if momentum_health.rsi_divergence:
        parts.append(f"RSI divergence ({momentum_health.rsi_divergence}) — this is a momentum warning that deserves respect.")
    if momentum_health.macd_divergence:
        parts.append(f"MACD divergence ({momentum_health.macd_divergence}) — another momentum signal flashing a warning.")
    if not bool(volume_analysis.get("volume_confirmation", False)):
        parts.append("Volume confirmation — without it, any breakout is suspect.")
    return " ".join(parts)


def _build_risk_assessment(
    situation: str,
    vocab: Dict[str, str],
    decision: str,
    risk_heat: str,
    momentum_health: MomentumHealth,
    latest_close: float,
    stop_loss: float,
) -> str:
    parts = [f"The main risk here is that {vocab['actor'].lower()} and the setup fails."]
    if risk_heat in ("High", "Extreme"):
        parts.append("Volatility is elevated, which means wider swings and a higher chance of stop-outs.")
    if momentum_health.classification in ("Peaking", "Turning"):
        parts.append("Momentum is at an inflection point. If it rolls over, the move could reverse faster than expected.")
    if decision == "BUY":
        parts.append(f"Your safety net is the stop loss near {stop_loss:.2f}. A close below that suggests the thesis is broken.")
    elif decision == "SELL":
        parts.append("The risk of a sharp oversold bounce is real. Markets can turn on a dime when sentiment shifts.")
    else:
        parts.append("The biggest risk is doing too much in a mixed environment. Patience is a position too.")
    return " ".join(parts)


def build_narrative(
    decision: str,
    confidence: str,
    score: float,
    trend: str,
    regime: str,
    volume_analysis: Dict[str, float | str | bool],
    momentum_health: MomentumHealth,
    latest_close: float,
    sma_20: float,
    sma_50: float,
    supports: List[float],
    resistances: List[float],
    stop_loss: float,
    risk_heat: str,
    expected_move: float,
) -> NarrativeSections:
    situation = detect_situation(
        decision=decision,
        confidence=confidence,
        score=score,
        trend=trend,
        regime=regime,
        volume_analysis=volume_analysis,
        momentum_health=momentum_health,
        latest_close=latest_close,
        sma_20=sma_20,
        sma_50=sma_50,
        supports=[s.price if hasattr(s, 'price') else s for s in supports],
        resistances=[r.price if hasattr(r, 'price') else r for r in resistances],
    )
    vocab = _SITUATION_VOCABULARY.get(situation, _SITUATION_VOCABULARY["Mixed Signals"])

    support_prices = [s.price if hasattr(s, 'price') else s for s in supports]
    resistance_prices = [r.price if hasattr(r, 'price') else r for r in resistances]

    return NarrativeSections(
        executive=_build_executive(situation, vocab, decision, confidence, trend, regime, latest_close, score),
        what_is_happening=_build_what_is_happening(
            situation, vocab, momentum_health, volume_analysis, latest_close, sma_20, sma_50
        ),
        what_could_happen_next=_build_what_could_happen_next(
            situation, vocab, decision, support_prices, resistance_prices, latest_close, expected_move
        ),
        what_to_watch=_build_what_to_watch(situation, support_prices, resistance_prices, momentum_health, volume_analysis),
        risk_assessment=_build_risk_assessment(situation, vocab, decision, risk_heat, momentum_health, latest_close, stop_loss),
        situation_tag=situation,
    )

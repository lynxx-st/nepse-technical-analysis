from __future__ import annotations

from typing import Dict, List, Optional

from .models import InvestorProfile, PatternSignal, StrategyPlan


RISK_MULTIPLIERS = {"low": 0.85, "medium": 1.0, "high": 1.15}


def build_strategy(
    current_price: float,
    investor: InvestorProfile,
    supports: List[float],
    resistances: List[float],
    atr_value: float,
    score: float,
    decision: str,
    confidence: str,
    trend: str,
    trendlines: Dict[str, float],
    fibonacci_levels: Dict[str, float],
    recent_swing_range: float,
    volume_analysis: Dict[str, float | str | bool],
    primary_pattern: Optional[PatternSignal] = None,
    regime: str = "Transitional",
) -> StrategyPlan:
    risk_multiplier = RISK_MULTIPLIERS[investor.risk_tolerance]
    structural_supports = [
        level
        for level in [
            *(supports[:3] if supports else []),
            trendlines.get("support_now"),
            fibonacci_levels.get("61.8%"),
            fibonacci_levels.get("78.6%"),
        ]
        if level is not None and level < current_price
    ]
    structural_resistances = [
        level
        for level in [
            *(resistances[:3] if resistances else []),
            trendlines.get("resistance_now"),
            fibonacci_levels.get("23.6%"),
            fibonacci_levels.get("38.2%"),
        ]
        if level is not None and level > current_price
    ]

    primary_support = max(structural_supports) if structural_supports else current_price - atr_value
    primary_resistance = min(structural_resistances) if structural_resistances else current_price + atr_value
    secondary_resistance = structural_resistances[1] if len(structural_resistances) > 1 else primary_resistance + recent_swing_range * 0.35

    structural_buffer = max(atr_value * 0.45 * risk_multiplier, recent_swing_range * 0.12)
    stop_loss = primary_support - structural_buffer
    invalidation = stop_loss - max(atr_value * 0.35, recent_swing_range * 0.08)
    sell_zone_low = max(primary_resistance, current_price + recent_swing_range * 0.18)
    sell_zone_high = max(secondary_resistance, sell_zone_low + recent_swing_range * 0.12)
    add_on_dip: Optional[float] = None
    if decision == "BUY" or (decision == "HOLD" and score > 0):
        add_on_dip = max(primary_support, stop_loss + structural_buffer * 0.85)

    breakout_entry = None
    pullback_entry = None
    realistic_target = sell_zone_low
    aggressive_target = sell_zone_high
    stretch_target: Optional[float] = None
    actionability = "Watchlist"

    if primary_pattern is not None:
        breakout_entry = primary_pattern.breakout_level
        pullback_entry = primary_support if primary_pattern.bias == "bullish" else primary_resistance
        if primary_pattern.realistic_target is not None:
            realistic_target = primary_pattern.realistic_target
        if primary_pattern.aggressive_target is not None:
            aggressive_target = primary_pattern.aggressive_target
        stretch_target = primary_pattern.stretch_target
        if primary_pattern.invalidation is not None:
            invalidation = float(primary_pattern.invalidation)
            stop_loss = invalidation if primary_pattern.bias == "bullish" else min(stop_loss, invalidation)
        if primary_pattern.state == "confirmed" and primary_pattern.bias == "bullish" and primary_pattern.volume_confirmed and decision != "SELL":
            actionability = "Actionable"
        elif primary_pattern.state == "forming":
            actionability = "Watchlist"
        elif primary_pattern.bias == "bearish" and primary_pattern.state == "confirmed":
            actionability = "Avoid"

    risk_anchor = breakout_entry if breakout_entry is not None else current_price
    risk_per_share = max(risk_anchor - stop_loss, 0.01)
    reward_per_share = max(realistic_target - risk_anchor, 0.01)
    risk_reward_ratio = reward_per_share / risk_per_share
    risk_reward_realistic = risk_reward_ratio
    risk_reward_aggressive = max(aggressive_target - risk_anchor, 0.01) / risk_per_share

    unrealized_pl = (current_price - investor.buy_price) * investor.quantity
    unrealized_pl_pct = ((current_price / investor.buy_price) - 1.0) * 100
    realistic_profit_margin_current_pct = ((realistic_target / current_price) - 1.0) * 100
    aggressive_profit_margin_current_pct = ((aggressive_target / current_price) - 1.0) * 100
    realistic_profit_margin_entry_pct = ((realistic_target / investor.buy_price) - 1.0) * 100
    aggressive_profit_margin_entry_pct = ((aggressive_target / investor.buy_price) - 1.0) * 100

    # Position sizing suggestion
    account_value = investor.buy_price * investor.quantity
    risk_pct_per_trade = {"low": 0.01, "medium": 0.02, "high": 0.035}[investor.risk_tolerance]
    max_risk_amount = account_value * risk_pct_per_trade
    suggested_shares = int(max_risk_amount / max(risk_per_share, 0.01))
    position_size_commentary = (
        f"With a {investor.risk_tolerance} risk tolerance, risking {risk_pct_per_trade*100:.1f}% of your position "
        f"(${max_risk_amount:.0f}) implies a maximum position of about {suggested_shares} shares at current risk levels. "
        f"You currently hold {investor.quantity} shares."
    )

    # Trailing stop logic
    trailing_stop_commentary: Optional[str] = None
    if "Uptrend" in trend and actionability == "Actionable":
        trail_distance = max(atr_value * 1.5, recent_swing_range * 0.25)
        trail_stop = current_price - trail_distance
        if trail_stop > stop_loss:
            trailing_stop_commentary = (
                f"In a strong uptrend, consider a trailing stop near {trail_stop:.2f} "
                f"({trail_distance:.2f} below current price). This protects profits while letting the trend run."
            )
        else:
            trailing_stop_commentary = (
                f"The current stop at {stop_loss:.2f} already acts as a de facto trailing stop. "
                f"Raise it to {current_price - atr_value:.2f} as the trend progresses."
            )
    elif "Downtrend" in trend:
        trailing_stop_commentary = (
            "In a downtrend, trailing stops are less useful for longs. "
            "Focus on the hard invalidation level to limit damage."
        )

    if actionability == "Actionable":
        summary = "A confirmed bullish setup is in place. The chart supports a staged entry with defined invalidation and scenario targets."
    elif decision == "BUY":
        summary = "Momentum and structure support a constructive bias. Accumulate selectively and protect below support."
    elif decision == "SELL" or actionability == "Avoid":
        summary = "The setup is weak or bearish-confirmed. Avoid fresh buying until structure improves."
    else:
        summary = "The setup is mixed or still forming. Treat it as a watchlist candidate until structure confirms."

    if bool(volume_analysis["volume_confirmation"]):
        volume_commentary = "The current move is volume-confirmed, which improves confidence in nearby levels."
    elif str(volume_analysis["accumulation_distribution_bias"]) == "Distribution":
        volume_commentary = "Distribution pressure is present. Treat rallies as weaker unless participation improves."
    elif float(volume_analysis["relative_volume"]) < 1.0:
        volume_commentary = "Breakout quality is weaker because participation is below average volume."
    else:
        volume_commentary = "Volume is neutral. Structure matters more than participation at the moment."

    if decision == "SELL":
        invalidation_text = f"Place stop loss near {stop_loss:.2f} with invalidation above {invalidation:.2f} (bearish thesis breaks if reached)."
    else:
        invalidation_text = f"Place stop loss near {stop_loss:.2f} with hard invalidation below {invalidation:.2f}."

    action_points = [
        f"Current unrealized return is {unrealized_pl_pct:.2f}% on {investor.quantity} shares.",
        f"Realistic target sits near {realistic_target:.2f}; aggressive target sits near {aggressive_target:.2f}.",
        invalidation_text,
        f"Reward-to-risk is {risk_reward_realistic:.2f} to the realistic target and {risk_reward_aggressive:.2f} to the aggressive target.",
        volume_commentary,
    ]
    if breakout_entry is not None:
        action_points.append(f"Breakout entry zone is near {breakout_entry:.2f}.")
    if pullback_entry is not None:
        action_points.append(f"Pullback entry zone is near {pullback_entry:.2f}.")
    if add_on_dip is not None:
        action_points.append(f"An add-on dip zone can be considered near {add_on_dip:.2f} if support holds.")

    return StrategyPlan(
        stance=decision,
        confidence=confidence,
        score=score,
        trend=trend,
        regime=regime,
        stop_loss=round(stop_loss, 2),
        invalidation=round(invalidation, 2),
        sell_zone_low=round(sell_zone_low, 2),
        sell_zone_high=round(sell_zone_high, 2),
        add_on_dip=round(add_on_dip, 2) if add_on_dip is not None else None,
        breakout_entry=round(breakout_entry, 2) if breakout_entry is not None else None,
        pullback_entry=round(pullback_entry, 2) if pullback_entry is not None else None,
        actionability=actionability,
        target_1=round(realistic_target, 2),
        target_2=round(aggressive_target, 2),
        realistic_target=round(realistic_target, 2),
        aggressive_target=round(aggressive_target, 2),
        stretch_target=round(stretch_target, 2) if stretch_target is not None else None,
        risk_reward_ratio=round(risk_reward_ratio, 2),
        risk_reward_realistic=round(risk_reward_realistic, 2),
        risk_reward_aggressive=round(risk_reward_aggressive, 2),
        realistic_profit_margin_current_pct=round(realistic_profit_margin_current_pct, 2),
        aggressive_profit_margin_current_pct=round(aggressive_profit_margin_current_pct, 2),
        realistic_profit_margin_entry_pct=round(realistic_profit_margin_entry_pct, 2),
        aggressive_profit_margin_entry_pct=round(aggressive_profit_margin_entry_pct, 2),
        unrealized_pl=round(unrealized_pl, 2),
        unrealized_pl_pct=round(unrealized_pl_pct, 2),
        summary=summary,
        volume_commentary=volume_commentary,
        action_points=action_points,
        position_size_commentary=position_size_commentary,
        trailing_stop_commentary=trailing_stop_commentary,
    )

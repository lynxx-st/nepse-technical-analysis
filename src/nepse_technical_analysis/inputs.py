from __future__ import annotations

from typing import Optional

from .models import InvestorProfile


VALID_RISK_LEVELS = {"low", "medium", "high"}


def _prompt_float(prompt: str) -> float:
    while True:
        raw = input(prompt).strip()
        try:
            value = float(raw)
        except ValueError:
            print("Enter a valid number.")
            continue
        if value <= 0:
            print("Value must be greater than zero.")
            continue
        return value


def _prompt_int(prompt: str) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
        except ValueError:
            print("Enter a whole number.")
            continue
        if value <= 0:
            print("Value must be greater than zero.")
            continue
        return value


def _normalize_risk_tolerance(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in VALID_RISK_LEVELS:
        raise ValueError("Risk tolerance must be low, medium, or high.")
    return normalized


def _prompt_risk_tolerance() -> str:
    while True:
        raw = input("Risk tolerance (low/medium/high): ").strip().lower()
        if raw in VALID_RISK_LEVELS:
            return raw
        print("Choose low, medium, or high.")


def collect_investor_profile(
    buy_price: Optional[float] = None,
    quantity: Optional[int] = None,
    risk_tolerance: Optional[str] = None,
) -> InvestorProfile:
    print("\nInvestor inputs")
    print("----------------")
    buy_price = buy_price if buy_price is not None else _prompt_float("Bought price per share: ")
    quantity = quantity if quantity is not None else _prompt_int("Quantity owned: ")
    risk_tolerance = _normalize_risk_tolerance(risk_tolerance) if risk_tolerance is not None else _prompt_risk_tolerance()
    return InvestorProfile(
        buy_price=float(buy_price),
        quantity=int(quantity),
        risk_tolerance=risk_tolerance,
    )

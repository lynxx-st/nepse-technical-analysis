from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from .loader import select_json_file


class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    BG_GREEN = "\033[42m"
    BG_RED = "\033[41m"
    BG_YELLOW = "\033[43m"


def _supports_color() -> bool:
    return sys.stdout.isatty()


def c(text: str, color: str = "") -> str:
    if not _supports_color():
        return text
    return f"{color}{text}{Colors.RESET}"


def print_header(text: str) -> None:
    print()
    print(c("=" * 60, Colors.BLUE))
    print(c(f"  {text}", Colors.BOLD + Colors.BLUE))
    print(c("=" * 60, Colors.BLUE))
    print()


def print_success(text: str) -> None:
    print(c(f"  ✓ {text}", Colors.GREEN))


def print_warning(text: str) -> None:
    print(c(f"  ⚠ {text}", Colors.YELLOW))


def print_error(text: str) -> None:
    print(c(f"  ✗ {text}", Colors.RED))


def print_info(text: str) -> None:
    print(c(f"  → {text}", Colors.CYAN))


def print_badge(decision: str, confidence: str) -> None:
    if decision == "BUY":
        badge_color = Colors.BG_GREEN + Colors.BOLD + Colors.WHITE
    elif decision == "SELL":
        badge_color = Colors.BG_RED + Colors.BOLD + Colors.WHITE
    else:
        badge_color = Colors.BG_YELLOW + Colors.BOLD + Colors.WHITE
    print()
    print(c(f"     DECISION: {decision}  |  CONFIDENCE: {confidence}", badge_color))
    print()


def print_progress(step: int, total: int, label: str) -> None:
    filled = int(30 * step / total)
    bar = "#" * filled + "-" * (30 - filled)
    print(f"\r  [{bar}] {step}/{total} {label}", end="", flush=True)
    if step == total:
        print()


def print_metric(label: str, value: str, signal: str = "neutral") -> None:
    color = Colors.GREEN if signal == "bullish" else Colors.RED if signal == "bearish" else Colors.YELLOW if signal == "caution" else Colors.WHITE
    label_pad = f"{label:.<30}"
    print(f"  {label_pad} {c(value, Colors.BOLD + color)}")


def print_table(rows: list[tuple[str, str]], title: Optional[str] = None) -> None:
    if title:
        print(c(f"\n  {title}", Colors.BOLD + Colors.BLUE))
    max_key = max(len(k) for k, _ in rows) if rows else 0
    for key, val in rows:
        print(f"  {key:>{max_key}} : {val}")
    print()


def print_divider() -> None:
    print(c("  " + "-" * 56, Colors.DIM))


def prompt_choice(question: str, choices: list[str], default: Optional[str] = None) -> str:
    print(c(f"\n  {question}", Colors.BOLD + Colors.CYAN))
    for i, ch in enumerate(choices, 1):
        marker = " (default)" if ch == default else ""
        print(f"    {i}. {ch}{marker}")
    while True:
        raw = input(c("  > ", Colors.YELLOW)).strip()
        if raw == "" and default is not None:
            return default
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(choices):
                return choices[idx]
        for ch in choices:
            if raw.lower() == ch.lower():
                return ch
        print_error("Invalid choice. Please try again.")


def prompt_float(question: str, default: Optional[float] = None) -> float:
    default_str = f" [{default}]" if default is not None else ""
    while True:
        raw = input(c(f"  {question}{default_str}: ", Colors.CYAN)).strip()
        if raw == "" and default is not None:
            return default
        try:
            value = float(raw)
            if value <= 0:
                print_error("Value must be greater than zero.")
                continue
            return value
        except ValueError:
            print_error("Enter a valid number.")


def prompt_int(question: str, default: Optional[int] = None) -> int:
    default_str = f" [{default}]" if default is not None else ""
    while True:
        raw = input(c(f"  {question}{default_str}: ", Colors.CYAN)).strip()
        if raw == "" and default is not None:
            return default
        try:
            value = int(raw)
            if value <= 0:
                print_error("Value must be greater than zero.")
                continue
            return value
        except ValueError:
            print_error("Enter a whole number.")


def prompt_yes_no(question: str, default: bool = True) -> bool:
    suffix = " [Y/n]" if default else " [y/N]"
    while True:
        raw = input(c(f"  {question}{suffix}: ", Colors.CYAN)).strip().lower()
        if raw == "":
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print_error("Please enter Y or N.")


def show_preview(result) -> None:
    print()
    print_divider()
    print(c("  QUICK PREVIEW", Colors.BOLD + Colors.BLUE))
    print_divider()
    print_badge(result.decision, result.confidence)
    print_metric("Latest Close", f"{result.latest_close:.2f}")
    print_metric("Trend", result.trend)
    print_metric("Regime", result.regime)
    print_metric("Composite Score", f"{result.score:.2f}")
    print_metric("Risk Heat", result.risk_metrics.risk_heat)
    print_metric("Momentum", result.momentum_health.classification)
    print_divider()
    print(c("  STRATEGY", Colors.BOLD + Colors.BLUE))
    print_metric("Stop Loss", f"{result.strategy.stop_loss:.2f}", "bearish")
    print_metric("Realistic Target", f"{result.strategy.realistic_target:.2f}", "bullish")
    print_metric("Aggressive Target", f"{result.strategy.aggressive_target:.2f}", "bullish")
    print_metric("RR Ratio", f"{result.strategy.risk_reward_realistic:.2f}")
    print_divider()
    print(c("  NARRATIVE", Colors.BOLD + Colors.BLUE))
    print(f"  {result.narrative.executive}")
    print()


def run_wizard(file_path_default: Optional[str] = None) -> dict:
    print_header("NEPSE Technical Analysis Wizard")
    print_info("Let's set up your analysis step by step.")
    print()

    if file_path_default:
        file_path = file_path_default
    else:
        print_info("Opening file picker... select your JSON stock file.")
        picked = select_json_file()
        if picked is None:
            print_error("No file selected. Exiting wizard.")
            sys.exit(1)
        file_path = str(picked)
        print_success(f"Selected: {file_path}")

    buy_price = prompt_float("Your buy price per share")
    quantity = prompt_int("Quantity owned")
    risk = prompt_choice("Risk tolerance", ["low", "medium", "high"], default="medium")
    detail = prompt_choice("Report detail level", ["brief", "full"], default="full")

    return {
        "file_path": file_path,
        "buy_price": buy_price,
        "quantity": quantity,
        "risk_tolerance": risk,
        "detail": detail,
    }

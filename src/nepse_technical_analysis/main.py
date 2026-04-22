from __future__ import annotations

import argparse
from pathlib import Path

from .app import run_analysis
from .cli_ui import run_wizard


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NEPSE Technical Analysis")
    parser.add_argument("--file", dest="file_path", help="Path to the NEPSE JSON file")
    parser.add_argument("--buy-price", type=float, dest="buy_price", help="Bought price per share")
    parser.add_argument("--quantity", type=int, dest="quantity", help="Quantity owned")
    parser.add_argument("--risk-tolerance", dest="risk_tolerance", help="low, medium, or high")
    parser.add_argument("--detail", dest="detail", default="full", help="brief or full report")
    parser.add_argument("--no-interactive", action="store_true", dest="no_interactive", help="Skip interactive prompts")
    parser.add_argument("--batch", action="store_true", dest="batch", help="Process all JSON files in directory")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[2]

    interactive = not args.no_interactive

    if args.batch:
        json_files = list(base_dir.glob("*.json"))
        print(f"Batch mode: found {len(json_files)} JSON files")
        for jf in json_files:
            print(f"\nProcessing {jf.name}...")
            result = run_analysis(
                base_dir,
                file_path=jf,
                buy_price=args.buy_price,
                quantity=args.quantity,
                risk_tolerance=args.risk_tolerance,
                interactive=False,
            )
            print(f"  Decision: {result.decision} ({result.confidence})")
            print(f"  Output: {result.output_dir}")
        return

    if not args.file_path and interactive:
        wizard = run_wizard()
        result = run_analysis(
            base_dir,
            file_path=Path(wizard["file_path"]),
            buy_price=wizard["buy_price"],
            quantity=wizard["quantity"],
            risk_tolerance=wizard["risk_tolerance"],
            interactive=True,
        )
    else:
        result = run_analysis(
            base_dir,
            file_path=Path(args.file_path) if args.file_path else None,
            buy_price=args.buy_price,
            quantity=args.quantity,
            risk_tolerance=args.risk_tolerance,
            interactive=interactive,
        )

    print()
    print("Analysis complete")
    print(f"Output folder : {result.output_dir}")
    print(f"Decision      : {result.decision} ({result.confidence})")
    print(f"Regime        : {result.regime}")
    print(f"Sell zone     : {result.strategy.sell_zone_low:.2f} - {result.strategy.sell_zone_high:.2f}")
    print(f"Stop loss     : {result.strategy.stop_loss:.2f}")
    if result.docx_path:
        print(f"Word report   : {result.docx_path}")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

from src.data.loader import load_market_data
from src.data.validation import validate_market_data
from src.data.quality import analyze_market_quality
from src.reporting.summary import print_data_summary


def main() -> None:
    print("STEP 1: Program started")

    parser = argparse.ArgumentParser(description="Strategy Discovery Engine")

    parser.add_argument("--input", required=True, help="Path to market CSV file")

    args = parser.parse_args()
    path = Path(args.input)

    print("STEP 2: Loading market data")

    data = load_market_data(path)

    print(f"STEP 3: Loaded {len(data):,} candles")

    validate_market_data(data)

    print("STEP 4: Basic validation passed")

    print_data_summary(data, path)

    print("STEP 5: Running quality analysis")

    quality_report = analyze_market_quality(data)

    print("\nSTEP 6: All analysis completed")

    print("\nFINAL RESULT:")
    print(quality_report)


if __name__ == "__main__":
    main()

from src.data.loader import load_market_data
from src.features.indicators import build_indicator_features

INPUT = "data/raw/EURUSD_M1.csv"

print("1. Loading EURUSD data...")
df = load_market_data(__import__("pathlib").Path(INPUT))

print("\n2. Calculating indicators...")
result = build_indicator_features(df)

print("\n3. Checking results...")

expected = [
    "SMA_20",
    "EMA_50",
    "RSI_14",
    "MACD_12_26_9_LINE",
    "ATR_14",
    "BB_20_2.0_UPPER",
    "BB_20_2.0_MIDDLE",
    "BB_20_2.0_LOWER",
]

for column in expected:
    if column not in result.columns:
        raise ValueError(f"Missing indicator: {column}")

    valid = result[column].notna().sum()
    print(f"{column}: {valid:,} valid values")

print("\n4. Checking infinite values...")

indicator_columns = [col for col in result.columns if col not in df.columns]

infinite_count = (
    result[indicator_columns].isin([float("inf"), float("-inf")]).sum().sum()
)

print(f"Infinite values: {infinite_count}")

print("\n5. Latest indicator values:")
print(result[expected].tail(5).to_string())

print("\n6. Total columns:", len(result.columns))
print("7. Total candles:", len(result))
print("\nINDICATOR TEST COMPLETED")

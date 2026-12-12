from pathlib import Path

from src.data.loader import load_market_data
from src.features.indicators import build_indicator_features
from src.features.price_action import build_price_action_features

print("1. Loading market data...")
df = load_market_data(Path("data/raw/EURUSD_M1.csv"))

print("\n2. Building indicators...")
df = build_indicator_features(df)

print("\n3. Building price action features...")
df = build_price_action_features(df)

print("\n4. Checking features...")

feature_columns = [
    col
    for col in df.columns
    if col
    not in [
        "Time",
        "Open",
        "High",
        "Low",
        "Close",
        "TickVolume",
        "Spread",
        "RealVolume",
    ]
]

print(f"Total features: {len(feature_columns)}")

print("\n5. Missing values:")
print(df[feature_columns].isna().sum().sort_values(ascending=False).head(15))

print("\n6. Infinite values:")
print(df[feature_columns].isin([float("inf"), float("-inf")]).sum().sum())

print("\n7. Latest feature values:")
print(df[feature_columns].tail(3).to_string())

print("\nFEATURE INTEGRATION TEST COMPLETED")

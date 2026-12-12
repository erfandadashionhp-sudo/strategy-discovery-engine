import pandas as pd


def validate_market_data(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Dataset is empty.")

    price_cols = ["Open", "High", "Low", "Close"]
    if df[price_cols].isna().any().any():
        raise ValueError("Missing or non-numeric OHLC values found.")

    invalid_ohlc = (
        (df["High"] < df[["Open", "Close", "Low"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
        | (df[price_cols] <= 0).any(axis=1)
    )
    if invalid_ohlc.any():
        raise ValueError(f"Invalid OHLC rows found: {int(invalid_ohlc.sum())}")

    if df["Time"].duplicated().any():
        raise ValueError(f"Duplicate timestamps found: {int(df['Time'].duplicated().sum())}")

    if not df["Time"].is_monotonic_increasing:
        raise ValueError("Timestamps are not strictly ordered.")

    print("DATA VALIDATION: PASSED")

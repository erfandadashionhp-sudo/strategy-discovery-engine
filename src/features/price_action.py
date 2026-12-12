import numpy as np
import pandas as pd


def build_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Candle structure
    candle_range = df["High"] - df["Low"]

    df["CANDLE_BODY"] = (df["Close"] - df["Open"]).abs()
    df["CANDLE_RANGE"] = candle_range
    df["UPPER_WICK"] = df["High"] - df[["Open", "Close"]].max(axis=1)
    df["LOWER_WICK"] = df[["Open", "Close"]].min(axis=1) - df["Low"]

    df["BODY_TO_RANGE"] = df["CANDLE_BODY"] / candle_range.replace(0, np.nan)

    df["CLOSE_POSITION"] = (df["Close"] - df["Low"]) / candle_range.replace(0, np.nan)

    # Candle direction
    df["CANDLE_DIRECTION"] = np.sign(df["Close"] - df["Open"])

    # Returns
    for period in (1, 3, 5, 10, 15, 30, 60):
        df[f"RETURN_{period}"] = df["Close"] / df["Close"].shift(period) - 1

    # Rolling volatility
    for period in (5, 10, 20, 50, 100):
        df[f"VOLATILITY_{period}"] = df["Close"].pct_change().rolling(period).std()

    # Rolling high and low
    for period in (10, 20, 50, 100):
        df[f"HIGH_{period}"] = df["High"].rolling(period).max()
        df[f"LOW_{period}"] = df["Low"].rolling(period).min()

    return df

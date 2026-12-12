import numpy as np
import pandas as pd


def add_sma(df: pd.DataFrame, periods=(10, 20, 50, 100, 200)):
    """Simple Moving Average."""
    for period in periods:
        df[f"SMA_{period}"] = (
            df["Close"].rolling(window=period, min_periods=period).mean()
        )
    return df


def add_ema(df: pd.DataFrame, periods=(10, 20, 50, 100, 200)):
    """Exponential Moving Average."""
    for period in periods:
        df[f"EMA_{period}"] = (
            df["Close"].ewm(span=period, adjust=False, min_periods=period).mean()
        )
    return df


def add_rsi(df: pd.DataFrame, periods=(7, 14, 21)):
    """Relative Strength Index using Wilder smoothing."""
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    for period in periods:
        avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

        avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
        rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)

        df[f"RSI_{period}"] = rsi

    return df


def add_macd(df: pd.DataFrame, configs=((12, 26, 9),)):
    """MACD line, signal line and histogram."""
    for fast, slow, signal in configs:
        fast_ema = df["Close"].ewm(span=fast, adjust=False, min_periods=fast).mean()

        slow_ema = df["Close"].ewm(span=slow, adjust=False, min_periods=slow).mean()

        macd = fast_ema - slow_ema
        signal_line = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()

        prefix = f"MACD_{fast}_{slow}_{signal}"

        df[f"{prefix}_LINE"] = macd
        df[f"{prefix}_SIGNAL"] = signal_line
        df[f"{prefix}_HIST"] = macd - signal_line

    return df


def add_atr(df: pd.DataFrame, periods=(7, 14, 21)):
    """Average True Range using Wilder smoothing."""
    previous_close = df["Close"].shift(1)

    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    for period in periods:
        df[f"ATR_{period}"] = true_range.ewm(
            alpha=1 / period, adjust=False, min_periods=period
        ).mean()

    return df


def add_bollinger_bands(df: pd.DataFrame, configs=((20, 2.0),)):
    """Bollinger Bands."""
    for period, multiplier in configs:
        middle = df["Close"].rolling(window=period, min_periods=period).mean()

        std = df["Close"].rolling(window=period, min_periods=period).std()

        prefix = f"BB_{period}_{multiplier}"

        df[f"{prefix}_UPPER"] = middle + multiplier * std
        df[f"{prefix}_MIDDLE"] = middle
        df[f"{prefix}_LOWER"] = middle - multiplier * std

    return df


def build_indicator_features(df: pd.DataFrame):
    """Build the initial indicator feature library."""
    df = df.copy()

    add_sma(df)
    add_ema(df)
    add_rsi(df)
    add_macd(df)
    add_atr(df)
    add_bollinger_bands(df)

    return df

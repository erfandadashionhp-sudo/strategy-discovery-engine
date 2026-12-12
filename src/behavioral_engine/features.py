"""Causal feature extraction for M1 candles and raw bid/ask ticks."""
from __future__ import annotations
import numpy as np
import pandas as pd


def _time_index(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data.columns = [str(c).strip().upper().strip("<>") for c in data.columns]
    if "TIME" in data.columns and "DATE" in data.columns:
        stamp = data["DATE"].astype(str).str.strip() + " " + data["TIME"].astype(str).str.strip()
        data.index = pd.to_datetime(stamp, errors="coerce")
    elif "TIME" in data.columns:
        parsed = pd.to_datetime(data["TIME"], errors="coerce")
        if parsed.notna().any():
            data.index = parsed
        elif not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("TIME column is not a parseable timestamp.")
    elif not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Input must have a DatetimeIndex, Time, or DATE and TIME columns.")
    data = data.loc[~data.index.isna()].sort_index()
    if data.empty:
        raise ValueError("No valid timestamps found.")
    return data


def build_tick_features(ticks: pd.DataFrame, rule: str = "1min") -> pd.DataFrame:
    """Aggregate BID/ASK ticks. LAST and VOLUME are optional."""
    data = _time_index(ticks)
    data.columns = [str(c).strip().upper() for c in data.columns]
    missing = {"BID", "ASK"} - set(data.columns)
    if missing:
        raise ValueError(f"Tick data missing columns: {sorted(missing)}")
    bid, ask = pd.to_numeric(data["BID"], errors="coerce"), pd.to_numeric(data["ASK"], errors="coerce")
    valid = bid.notna() & ask.notna() & (bid > 0) & (ask >= bid)
    data = data.loc[valid].copy()
    bid, ask = bid.loc[valid], ask.loc[valid]
    if data.empty:
        raise ValueError("No valid bid/ask ticks.")
    mid, spread = (bid + ask) / 2.0, ask - bid
    delta = mid.diff()
    sign = np.sign(delta)
    work = pd.DataFrame(index=data.index)
    work["mid"], work["spread"] = mid, spread
    work["uptick"], work["downtick"] = (sign > 0).astype(float), (sign < 0).astype(float)
    work["signed_move"], work["abs_move"] = delta.fillna(0.0), delta.abs().fillna(0.0)
    out = work.resample(rule, label="right", closed="right").agg(
        tick_count=("mid", "count"), mid_open=("mid", "first"), mid_high=("mid", "max"),
        mid_low=("mid", "min"), mid_close=("mid", "last"), spread_median=("spread", "median"),
        spread_p90=("spread", lambda x: x.quantile(.90)), upticks=("uptick", "sum"),
        downticks=("downtick", "sum"), signed_move=("signed_move", "sum"),
        absolute_tick_move=("abs_move", "sum"))
    out = out.loc[out.tick_count > 0].copy()
    directional = out.upticks + out.downticks
    out["tick_imbalance"] = ((out.upticks - out.downticks) / directional.replace(0, np.nan)).fillna(0.0)
    out["mid_return"] = out.mid_close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["range"] = out.mid_high - out.mid_low
    out["price_efficiency"] = (out.signed_move.abs() / out.absolute_tick_move.replace(0, np.nan)).clip(0, 1).fillna(0.0)
    out["tick_rate"] = out.tick_count / pd.Timedelta(rule).total_seconds()
    return out


def build_candle_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Build normalized candle-shape and short-horizon dynamics features."""
    data = _time_index(candles)
    data.columns = [str(c).strip().upper() for c in data.columns]
    required = {"OPEN", "HIGH", "LOW", "CLOSE"}
    if required - set(data.columns):
        raise ValueError(f"Candle data missing columns: {sorted(required - set(data.columns))}")
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=list(required)).copy()
    if data.empty:
        raise ValueError("No valid OHLC candles.")
    if ((data.HIGH < data[["OPEN", "CLOSE", "LOW"]].max(axis=1)) |
        (data.LOW > data[["OPEN", "CLOSE", "HIGH"]].min(axis=1)) | (data.LOW <= 0)).any():
        raise ValueError("Invalid OHLC relationship detected.")
    eps = 1e-12
    candle_range = (data.HIGH - data.LOW).clip(lower=eps)
    body = data.CLOSE - data.OPEN
    result = pd.DataFrame(index=data.index)
    result["return_1"] = data.CLOSE.pct_change().fillna(0.0)
    result["body_ratio"] = body / candle_range
    result["upper_wick_ratio"] = (data.HIGH - data[["OPEN", "CLOSE"]].max(axis=1)) / candle_range
    result["lower_wick_ratio"] = (data[["OPEN", "CLOSE"]].min(axis=1) - data.LOW) / candle_range
    result["range_pct"] = candle_range / data.CLOSE.replace(0, np.nan)
    result["direction"] = np.sign(body)
    result["momentum_3"] = data.CLOSE.pct_change(3).fillna(0.0)
    result["volatility_5"] = result.return_1.rolling(5, min_periods=2).std().fillna(0.0)
    result["range_expansion"] = (candle_range / candle_range.rolling(20, min_periods=3).median().replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    if "TICKVOL" in data:
        volume = pd.to_numeric(data.TICKVOL, errors="coerce").fillna(0.0)
        baseline = volume.rolling(20, min_periods=3).median().replace(0, np.nan)
        result["activity_ratio"] = (volume / baseline).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return result

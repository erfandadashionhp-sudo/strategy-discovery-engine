"""Observable proxies for synchronized short-term market behavior."""
from __future__ import annotations
import numpy as np
import pandas as pd


def classify_crowd_behavior(features: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    data = features.copy()
    if "return_1" not in data and "mid_return" not in data:
        raise ValueError("Features must contain return_1 or mid_return")
    ret = pd.to_numeric(data["return_1"] if "return_1" in data else data["mid_return"], errors="coerce").fillna(0.0)
    direction = np.sign(ret)
    agreement = direction.rolling(lookback, min_periods=lookback).apply(lambda x: abs(np.sign(x).sum()) / len(x), raw=True)
    momentum = ret.rolling(lookback, min_periods=lookback).sum()
    vol = ret.rolling(max(lookback * 3, 10), min_periods=lookback).std()
    scale = vol * np.sqrt(lookback)
    fallback_scale = ret.abs().rolling(lookback, min_periods=lookback).mean() * np.sqrt(lookback)
    scale = scale.where(scale > 1e-12, fallback_scale).replace(0, np.nan)
    norm_mom = (momentum / scale).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    imbalance = pd.to_numeric(data["tick_imbalance"], errors="coerce") if "tick_imbalance" in data else pd.Series(0.0, index=data.index)
    rate = pd.to_numeric(data["tick_rate"], errors="coerce") if "tick_rate" in data else pd.Series(0.0, index=data.index)
    activity = (rate / rate.rolling(20, min_periods=3).median().replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    labels = pd.Series("NEUTRAL", index=data.index, dtype="object")
    ready = agreement.notna()
    up = (agreement >= .70) & (momentum > 0) & (norm_mom >= 1.0)
    down = (agreement >= .70) & (momentum < 0) & (norm_mom <= -1.0)
    labels.loc[ready & up & ((activity >= 1.5) | (imbalance > .25))] = "BULLISH_HERD_LIKE"
    labels.loc[ready & down & ((activity >= 1.5) | (imbalance < -.25))] = "BEARISH_HERD_LIKE"
    labels.loc[ready & (norm_mom.abs() >= 1.5) & (agreement < .55)] = "DISAGREEMENT"
    labels.loc[ready & (norm_mom.abs() < .5) & (activity >= 2.0)] = "HIGH_ACTIVITY_LOW_PROGRESS"
    result = pd.DataFrame(index=data.index)
    result["behavior"] = labels
    result["directional_agreement"] = agreement.fillna(0.0)
    result["normalized_momentum"] = norm_mom
    result["activity_ratio"] = activity
    result["crowd_score"] = (agreement.fillna(0.0) * norm_mom.abs().clip(0, 3) / 3).clip(0, 1)
    return result

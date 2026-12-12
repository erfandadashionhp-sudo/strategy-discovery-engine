"""Quantized recurring feature states and out-of-sample outcome summaries."""
from __future__ import annotations
import numpy as np
import pandas as pd

DEFAULT_FEATURES = ("return_1", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
                    "range_expansion", "momentum_3", "volatility_5")


def discover_recurring_patterns(features: pd.DataFrame, close: pd.Series, horizon: int = 5,
                                min_occurrences: int = 10, bins: int = 4,
                                feature_columns: tuple[str, ...] = DEFAULT_FEATURES
                                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return row assignments and pattern outcomes; future returns are evaluation-only."""
    if horizon < 1 or min_occurrences < 2 or bins < 2:
        raise ValueError("horizon>=1, min_occurrences>=2 and bins>=2 are required")
    close = close.reindex(features.index)
    cols = [c for c in feature_columns if c in features.columns]
    if not cols:
        raise ValueError("No discovery feature columns are present")
    x = features[cols].apply(pd.to_numeric, errors="coerce")
    parts = []
    for col in cols:
        bucket = np.floor(x[col].rank(method="average", pct=True) * bins).clip(0, bins - 1)
        parts.append(bucket.fillna(-1).astype(int).astype(str).rename(col))
    signature = pd.concat(parts, axis=1).agg("|".join, axis=1)
    price = pd.to_numeric(close, errors="coerce")
    forward = price.shift(-horizon) / price - 1.0
    rows = pd.DataFrame({"pattern_id": signature, "future_return": forward}, index=features.index)
    rows["occurrence_number"] = rows.groupby("pattern_id").cumcount() + 1
    valid = rows.dropna(subset=["future_return"])
    summary = valid.groupby("pattern_id").agg(
        occurrences=("future_return", "size"),
        mean_forward_return=("future_return", "mean"),
        median_forward_return=("future_return", "median"),
        hit_rate=("future_return", lambda s: float((s > 0).mean())),
        outcome_std=("future_return", "std")).reset_index()
    summary = summary.loc[summary.occurrences >= min_occurrences].copy()
    summary["stability_score"] = (summary.hit_rate - .5).abs() * np.log1p(summary.occurrences) / (1 + summary.outcome_std.fillna(0) * 100)
    summary = summary.sort_values(["stability_score", "occurrences"], ascending=[False, False]).reset_index(drop=True)
    return rows, summary

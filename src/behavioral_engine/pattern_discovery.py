"""Quantized recurring feature states with train-fitted bins and forward evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd

DEFAULT_FEATURES = ("return_1", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
                    "range_expansion", "momentum_3", "volatility_5")


def discover_recurring_patterns(features: pd.DataFrame, close: pd.Series, horizon: int = 5,
                                min_occurrences: int = 10, bins: int = 4,
                                feature_columns: tuple[str, ...] = DEFAULT_FEATURES,
                                train_fraction: float = 0.60
                                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign patterns using quantile boundaries fitted only on the initial training period.

    Forward returns are strictly evaluation targets. The summary reports training
    and later-period outcomes separately; no future observations set feature bins.
    """
    if horizon < 1 or min_occurrences < 2 or bins < 2:
        raise ValueError("horizon>=1, min_occurrences>=2 and bins>=2 are required")
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be in [0.5, 1)")
    close = pd.to_numeric(close.reindex(features.index), errors="coerce")
    cols = [c for c in feature_columns if c in features.columns]
    if not cols:
        raise ValueError("No discovery feature columns are present")
    x = features[cols].apply(pd.to_numeric, errors="coerce")
    split = max(1, int(len(x) * train_fraction))
    train_x = x.iloc[:split]
    parts = []
    for col in cols:
        reference = train_x[col].dropna()
        if reference.empty:
            edges = np.array([-np.inf, np.inf])
        else:
            quantiles = np.linspace(0, 1, bins + 1)[1:-1]
            cuts = np.unique(reference.quantile(quantiles).to_numpy())
            edges = np.r_[-np.inf, cuts, np.inf]
        bucket = pd.cut(x[col], bins=edges, labels=False, include_lowest=True)
        parts.append(bucket.fillna(-1).astype(int).astype(str).rename(col))
    signature = pd.concat(parts, axis=1).agg("|".join, axis=1)
    forward = close.shift(-horizon) / close - 1.0
    rows = pd.DataFrame({"pattern_id": signature, "future_return": forward}, index=features.index)
    rows["period"] = np.where(np.arange(len(rows)) < split, "train", "later")
    valid = rows.dropna(subset=["future_return"]).copy()
    # A training sample is usable only when its entire forward horizon remains
    # inside the training segment; otherwise its target crosses the split.
    valid.iloc[:split, valid.columns.get_loc("future_return")] = valid.iloc[:split]["future_return"]
    valid.loc[valid.index[:max(0, split - horizon)], "period"] = "train"
    valid.loc[valid.index[max(0, split - horizon):], "period"] = "later"
    summary = valid.groupby(["pattern_id", "period"]).agg(
        occurrences=("future_return", "size"),
        mean_forward_return=("future_return", "mean"),
        median_forward_return=("future_return", "median"),
        hit_rate=("future_return", lambda s: float((s > 0).mean())),
        outcome_std=("future_return", "std")).reset_index()
    summary = summary.loc[summary.occurrences >= min_occurrences].copy()
    summary["stability_score"] = (summary.hit_rate - .5).abs() * np.log1p(summary.occurrences) / (
        1 + summary.outcome_std.fillna(0.0) * 100)
    summary = summary.sort_values(["period", "stability_score", "occurrences"],
                                  ascending=[True, False, False]).reset_index(drop=True)
    return rows, summary

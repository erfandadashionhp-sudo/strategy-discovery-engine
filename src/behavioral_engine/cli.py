"""Command-line runner for the M1 behavioral discovery research pipeline."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from .streaming import iter_tick_bars
from .features import build_candle_features
from .crowd_behavior import classify_crowd_behavior
from .pattern_discovery import discover_recurring_patterns


def _read_candles(path: str, chunksize: int, separator: str) -> pd.DataFrame:
    chunks = []
    for chunk in pd.read_csv(path, sep=separator, engine="python", chunksize=chunksize):
        chunk.columns = [str(c).strip().upper().strip("<>") for c in chunk.columns]
        if "DATE" in chunk and "TIME" in chunk:
            chunk["Time"] = pd.to_datetime(chunk["DATE"].astype(str)+" "+chunk["TIME"].astype(str), errors="coerce")
        elif "TIME" in chunk:
            chunk["Time"] = pd.to_datetime(chunk["TIME"], errors="coerce")
        chunks.append(chunk)
    if not chunks:
        raise ValueError("Candle file is empty.")
    data = pd.concat(chunks, ignore_index=True)
    data = data.dropna(subset=["Time"]).sort_values("Time").drop_duplicates("Time", keep="last")
    data = data.set_index("Time")
    return data


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.kind == "tick":
        bars = pd.concat(iter_tick_bars(args.input, chunksize=args.chunksize, sep=args.separator))
        # Tick bars are already one-minute mid-price OHLC-like observations.
        features = bars.rename(columns={"mid_open":"OPEN","mid_high":"HIGH","mid_low":"LOW","mid_close":"CLOSE"})
        features["return_1"] = features["CLOSE"].pct_change().fillna(0.0)
        features["body_ratio"] = (features["CLOSE"]-features["OPEN"])/(features["HIGH"]-features["LOW"]).replace(0,1e-12)
        features["upper_wick_ratio"] = (features["HIGH"]-features[["OPEN","CLOSE"]].max(axis=1))/(features["HIGH"]-features["LOW"]).replace(0,1e-12)
        features["lower_wick_ratio"] = (features[["OPEN","CLOSE"]].min(axis=1)-features["LOW"])/(features["HIGH"]-features["LOW"]).replace(0,1e-12)
        features["range_expansion"] = (features["range"]/features["range"].rolling(20,min_periods=3).median().replace(0,float("nan"))).fillna(1.0)
        features["momentum_3"] = features["CLOSE"].pct_change(3).fillna(0.0)
        features["volatility_5"] = features["return_1"].rolling(5,min_periods=2).std().fillna(0.0)
        close = features["CLOSE"]
        features = features.join(bars[["tick_imbalance","tick_rate","spread_median","spread_p90","price_efficiency"]])
    else:
        candles = _read_candles(args.input, args.chunksize, args.separator)
        features = build_candle_features(candles)
        if "TICKVOL" in candles:
            features["tick_rate"] = pd.to_numeric(candles["TICKVOL"], errors="coerce").fillna(0.0)
        close = candles["CLOSE"]
    behavior = classify_crowd_behavior(features, lookback=args.lookback)
    rows, patterns = discover_recurring_patterns(features, close, horizon=args.horizon,
                                                  min_occurrences=args.min_occurrences,
                                                  train_fraction=args.train_fraction)
    result = features.join(behavior)
    result.to_csv(output/"behavioral_timeline.csv", index_label="Time")
    rows.to_csv(output/"pattern_occurrences.csv", index_label="Time")
    patterns.to_csv(output/"pattern_summary.csv", index=False)
    print(f"Processed {len(result):,} one-minute rows")
    print(f"Recurring patterns meeting minimum count: {len(patterns):,}")
    print(f"Output directory: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Discover M1 crowd-like behavior and recurring price patterns.")
    parser.add_argument("--kind", choices=["tick","candle"], required=True)
    parser.add_argument("--input", required=True, help="Local CSV path")
    parser.add_argument("--output", default="reports/behavioral")
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument("--separator", default=r"\s+", help="Input delimiter (default: whitespace; use ';' for semicolon CSV)")
    parser.add_argument("--lookback", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=5, help="Forward evaluation horizon in minutes")
    parser.add_argument("--min-occurrences", type=int, default=10)
    parser.add_argument("--train-fraction", type=float, default=.60)
    args = parser.parse_args()
    if not 0.5 <= args.train_fraction < 1:
        parser.error("--train-fraction must be in [0.5, 1)")
    run(args)


if __name__ == "__main__":
    main()

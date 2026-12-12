"""Memory-bounded aggregation of large MetaTrader tick CSV exports."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np


def iter_tick_bars(path: str | Path, chunksize: int = 500_000, sep: str | None = r"\s+"):
    """Yield completed 1-minute BID/ASK bars from a large DATE/TIME tick file.

    Keeps only one unfinished minute between chunks. Tick direction is calculated
    across chunk boundaries. Input is expected to be chronological.
    """
    if chunksize < 2:
        raise ValueError("chunksize must be at least 2")
    # Only the first four fields are needed. This also tolerates blank LAST/VOLUME
    # fields in whitespace-delimited MetaTrader tick exports.
    reader = pd.read_csv(path, sep=sep, engine="python", chunksize=chunksize, usecols=[0, 1, 2, 3])
    carry = pd.DataFrame()
    previous_mid = None
    last_timestamp = None

    def aggregate(frame):
        grouped = frame.groupby("_minute", sort=True)
        out = grouped.agg(
            tick_count=("_mid", "size"), mid_open=("_mid", "first"),
            mid_high=("_mid", "max"), mid_low=("_mid", "min"),
            mid_close=("_mid", "last"), spread_median=("_spread", "median"),
            spread_p90=("_spread", lambda s: s.quantile(.90)),
            upticks=("_up", "sum"), downticks=("_down", "sum"),
            signed_move=("_delta", "sum"), absolute_tick_move=("_abs_delta", "sum")
        )
        directional = out.upticks + out.downticks
        out["tick_imbalance"] = ((out.upticks-out.downticks)/directional.replace(0, np.nan)).fillna(0.0)
        out["mid_return"] = out.mid_close.pct_change().replace([np.inf,-np.inf],np.nan).fillna(0.0)
        out["range"] = out.mid_high-out.mid_low
        out["price_efficiency"] = (out.signed_move.abs()/out.absolute_tick_move.replace(0,np.nan)).clip(0,1).fillna(0.0)
        out["tick_rate"] = out.tick_count/60.0
        out.index.name = "Time"
        return out

    for raw in reader:
        raw.columns = [str(c).strip().upper().strip("<>") for c in raw.columns]
        if "DATE" not in raw or "TIME" not in raw or not {"BID","ASK"}.issubset(raw.columns):
            raise ValueError("Tick CSV must contain DATE, TIME, BID and ASK columns.")
        stamp = pd.to_datetime(raw["DATE"].astype(str).str.strip()+" "+raw["TIME"].astype(str).str.strip(), errors="coerce")
        bid, ask = pd.to_numeric(raw.BID, errors="coerce"), pd.to_numeric(raw.ASK, errors="coerce")
        valid = stamp.notna() & bid.notna() & ask.notna() & (bid>0) & (ask>=bid)
        current = pd.DataFrame({"_time":stamp[valid], "_mid":((bid[valid]+ask[valid])/2).to_numpy(),
                                "_spread":(ask[valid]-bid[valid]).to_numpy()})
        if current.empty:
            continue
        if last_timestamp is not None and current._time.iloc[0] < last_timestamp:
            raise ValueError("Tick timestamps are not chronological; sort/repair source before processing.")
        last_timestamp = current._time.iloc[-1]
        delta = current["_mid"].diff()
        if previous_mid is not None:
            delta.iloc[0] = current["_mid"].iloc[0]-previous_mid
        previous_mid = float(current["_mid"].iloc[-1])
        current["_delta"] = delta.fillna(0.0).to_numpy()
        current["_abs_delta"] = current["_delta"].abs()
        current["_up"] = (current["_delta"]>0).astype(float)
        current["_down"] = (current["_delta"]<0).astype(float)
        current["_minute"] = current["_time"].dt.floor("min")
        combined = pd.concat([carry, current], ignore_index=True)
        if combined.empty:
            continue
        last_minute = combined["_minute"].iloc[-1]
        complete = combined.loc[combined["_minute"] < last_minute]
        carry = combined.loc[combined["_minute"] == last_minute].copy()
        if not complete.empty:
            yield aggregate(complete)
    if not carry.empty:
        yield aggregate(carry)

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import load_market_data
from src.backtesting.engine import run_backtest

DATA_PATH = Path("data/raw/EURUSD_M1.csv")

print("=" * 55)
print("REAL EURUSD M1 BACKTEST")
print("=" * 55)

start = time.perf_counter()

# 1. Load real market data
print("\nSTEP 1: Loading market data...")

df = load_market_data(DATA_PATH)

print(f"Rows: {len(df):,}")
print(f"Start: {df['Time'].iloc[0]}")
print(f"End:   {df['Time'].iloc[-1]}")

# 2. Calculate indicators
print("\nSTEP 2: Calculating moving averages...")

fast_ma = df["Close"].rolling(20).mean()
slow_ma = df["Close"].rolling(50).mean()

# 3. Generate signals
print("\nSTEP 3: Generating trading signals...")

signals = pd.Series(np.where(fast_ma > slow_ma, 1, -1), index=df.index)

signals[slow_ma.isna()] = 0

# 4. Estimate spread from real data
print("\nSTEP 4: Calculating spread...")

median_spread_points = df["Spread"].median()

# EURUSD 5-digit pricing: 10 points = 1 pip
spread_pips = median_spread_points / 10.0

print(f"Median spread: {median_spread_points:.2f} points")
print(f"Estimated spread: {spread_pips:.2f} pips")

# 5. Run backtest
print("\nSTEP 5: Running backtest...")

result = run_backtest(
    df=df,
    signals=signals,
    initial_balance=10_000,
    pip_size=0.0001,
    spread_pips=spread_pips,
    slippage_pips=0.2,
    commission_pips=0.0,
    lots=0.1,
    pip_value_per_lot=10.0,
)

elapsed = time.perf_counter() - start

# 6. Display results
print("\n" + "=" * 55)
print("BACKTEST RESULTS")
print("=" * 55)

for key, value in result["summary"].items():
    print(f"{key}: {value}")

print("\nTRADING PERIOD:")
print(f"From: {df['Time'].iloc[0]}")
print(f"To:   {df['Time'].iloc[-1]}")

print("\nPERFORMANCE:")
print(f"Processed candles: {len(df):,}")
print(f"Execution time: {elapsed:.2f} seconds")
print(f"Candles per second: {len(df)/elapsed:,.0f}")

print("\nFIRST 10 TRADES:")
print(result["trades"].head(10).to_string(index=False))

# 7. Save reports
Path("reports").mkdir(exist_ok=True)

result["trades"].to_csv("reports/real_data_trades.csv", index=False)

result["equity_curve"].to_csv("reports/real_data_equity.csv", index=False)

print("\nReports saved in reports/")
print("\nREAL DATA TEST COMPLETED")

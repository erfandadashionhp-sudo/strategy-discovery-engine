import pandas as pd

from src.backtesting.engine import run_backtest

df = pd.DataFrame(
    {
        "Time": pd.date_range("2025-01-01", periods=6, freq="min"),
        "Open": [
            1.1000,
            1.1000,
            1.1010,
            1.1000,
            1.0990,
            1.0985,
        ],
        "Close": [
            1.1000,
            1.1010,
            1.1005,
            1.0995,
            1.0985,
            1.0980,
        ],
    }
)

signals = pd.Series([1, 1, 0, -1, -1, 0])

print("Running controlled backtest...")

result = run_backtest(
    df=df,
    signals=signals,
    initial_balance=10_000,
    pip_size=0.0001,
    spread_pips=1.0,
    slippage_pips=0.2,
    commission_pips=0.0,
    lots=0.1,
    pip_value_per_lot=10.0,
)

print("\nSUMMARY:")
for key, value in result["summary"].items():
    print(f"{key}: {value}")

print("\nTRADES:")
print(result["trades"].to_string(index=False))

print("\nEXPECTED RESULTS:")
print("Net Pips: 7.2")
print("Net Profit: $7.20")
print("Final Balance: $10,007.20")

assert result["summary"]["TotalTrades"] == 2
assert abs(result["summary"]["NetPips"] - 7.2) < 1e-8
assert abs(result["summary"]["NetProfitMoney"] - 7.2) < 1e-8
assert abs(result["summary"]["FinalBalance"] - 10007.2) < 1e-8

print("\nALL TESTS PASSED")

from pathlib import Path
import pandas as pd


def print_data_summary(df: pd.DataFrame, source: Path) -> None:
    print("\n=== MARKET DATA SUMMARY ===")
    print(f"Source:       {source}")
    print(f"Rows:         {len(df):,}")
    print(f"First bar:    {df['Time'].iloc[0]}")
    print(f"Last bar:     {df['Time'].iloc[-1]}")
    print(f"Duplicates:   {int(df['Time'].duplicated().sum())}")
    print(f"Missing OHLC: {int(df[['Open','High','Low','Close']].isna().sum().sum())}")
    print("===========================\n")

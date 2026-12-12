import pandas as pd

FILE = r"C:\Users\Erfan\Desktop\New folder\EURUSD_M5.csv"

df = pd.read_csv(FILE, sep="\t", nrows=10000, dtype=str)

print("COLUMNS:")
print(df.columns.tolist())

print("\nFIRST 10 ROWS:")
print(df.head(10).to_string(index=False))

bid = pd.to_numeric(df["<BID>"], errors="coerce")
ask = pd.to_numeric(df["<ASK>"], errors="coerce")

spread = ask - bid

print("\nCORRECTED SPREAD REPORT:")
print(f"Rows: {len(df):,}")
print(f"Invalid BID/ASK: {(bid.isna() | ask.isna()).sum():,}")
print(f"Zero spreads: {(spread == 0).sum():,}")
print(f"Negative spreads: {(spread < 0).sum():,}")
print(f"Median spread: {spread.median():.8f}")
print(f"95th percentile: {spread.quantile(0.95):.8f}")
print(f"Maximum spread: {spread.max():.8f}")

print("\nFLAGS DISTRIBUTION:")
print(df["<FLAGS>"].value_counts(dropna=False))

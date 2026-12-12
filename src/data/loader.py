from pathlib import Path
import pandas as pd


def load_market_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    print("1. Opening file...", flush=True)

    with open(path, "r", encoding="utf-8-sig") as f:
        first_line = f.readline()

    sep = "\t" if "\t" in first_line else ";" if ";" in first_line else ","

    print("2. Reading CSV...", flush=True)

    df = pd.read_csv(path, sep=sep, dtype=str, low_memory=False)

    print(f"3. CSV loaded: {len(df):,} rows", flush=True)

    df.columns = [
        str(c).strip().replace('"', "").replace("<", "").replace(">", "").upper()
        for c in df.columns
    ]

    print("4. Converting dates...", flush=True)

    time_parts = []
    chunk_size = 200_000

    for start in range(0, len(df), chunk_size):
        end = min(start + chunk_size, len(df))

        print(f"Processing rows {start:,} to {end:,}", flush=True)

        part = pd.to_datetime(
            df["DATE"].iloc[start:end].str.strip()
            + " "
            + df["TIME"].iloc[start:end].str.strip(),
            format="%Y.%m.%d %H:%M:%S",
            errors="coerce",
        )

        time_parts.append(part)

    df["Time"] = pd.concat(time_parts, ignore_index=True)

    print("5. Dates converted.", flush=True)

    mapping = {
        "OPEN": "Open",
        "HIGH": "High",
        "LOW": "Low",
        "CLOSE": "Close",
        "TICKVOL": "TickVolume",
        "SPREAD": "Spread",
        "VOL": "RealVolume",
    }

    df = df.rename(columns=mapping)

    print("6. Converting numeric columns...", flush=True)

    required = [
        "Time",
        "Open",
        "High",
        "Low",
        "Close",
        "TickVolume",
        "Spread",
        "RealVolume",
    ]

    for col in required[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("7. Numeric conversion completed.", flush=True)

    if df["Time"].isna().any():
        raise ValueError("Invalid timestamps found.")

    print("8. Sorting data...", flush=True)

    df = df[required].sort_values("Time").reset_index(drop=True)

    print("9. Loading completed successfully.", flush=True)

    return df

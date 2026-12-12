from __future__ import annotations

import pandas as pd


def analyze_market_quality(df: pd.DataFrame) -> dict:
    """
    Analyze historical market data quality.
    Does not modify or delete any market data.
    """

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

    missing_columns = [c for c in required if c not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df.empty:
        raise ValueError("Market dataset is empty.")

    print("\n" + "=" * 55)
    print("       MARKET DATA QUALITY REPORT")
    print("=" * 55)

    report = {}

    # 1. Basic information
    report["total_rows"] = len(df)
    report["duplicate_times"] = int(df["Time"].duplicated().sum())

    print(f"\nTotal candles: {report['total_rows']:,}")
    print(f"Duplicate timestamps: {report['duplicate_times']:,}")

    # 2. Missing values
    price_columns = ["Open", "High", "Low", "Close"]

    missing_prices = int(df[price_columns].isna().sum().sum())
    report["missing_prices"] = missing_prices

    print(f"Missing OHLC values: {missing_prices:,}")

    # 3. Invalid OHLC candles
    invalid_ohlc = (
        (df["High"] < df[["Open", "Close", "Low"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
        | (df[price_columns] <= 0).any(axis=1)
    )

    invalid_count = int(invalid_ohlc.sum())
    report["invalid_ohlc"] = invalid_count

    print(f"Invalid OHLC candles: {invalid_count:,}")

    # 4. Negative volume and spread
    negative_spread = int((df["Spread"] < 0).sum())
    negative_tick_volume = int((df["TickVolume"] < 0).sum())
    zero_tick_volume = int((df["TickVolume"] == 0).sum())

    report["negative_spread"] = negative_spread
    report["negative_tick_volume"] = negative_tick_volume
    report["zero_tick_volume"] = zero_tick_volume

    print(f"Negative spreads: {negative_spread:,}")
    print(f"Negative tick volumes: {negative_tick_volume:,}")
    print(f"Zero tick volumes: {zero_tick_volume:,}")

    # 5. Spread statistics
    spread = df["Spread"].dropna()

    if not spread.empty:
        report["spread_median"] = float(spread.median())
        report["spread_95_percentile"] = float(spread.quantile(0.95))
        report["spread_max"] = float(spread.max())

        print("\nSPREAD STATISTICS")
        print(f"Median: {report['spread_median']:.2f}")
        print(f"95th percentile: {report['spread_95_percentile']:.2f}")
        print(f"Maximum: {report['spread_max']:.2f}")

    # 5.1 Spread anomaly analysis
    print("\nSPREAD ANOMALY ANALYSIS")

    thresholds = [10, 20, 30, 50, 100]

    for threshold in thresholds:
        count = int((df["Spread"] > threshold).sum())
        percentage = count / len(df) * 100

        print(f"Spread > {threshold}: " f"{count:,} candles ({percentage:.3f}%)")

    print("\nTOP 20 HIGHEST SPREAD CANDLES")

    top_spreads = df.nlargest(20, "Spread")[
        ["Time", "Spread", "Open", "High", "Low", "Close"]
    ]

    print(top_spreads.to_string(index=False))

    # 5.2 Hourly spread analysis
    # print("\nHOURLY SPREAD ANALYSIS")

    # hourly = (
    #     df.assign(Hour=df["Time"].dt.hour)
    #     .groupby("Hour")
    #     .agg(
    #         Candles=("Spread", "size"),
    #         Median=("Spread", "median"),
    #         P95=("Spread", lambda x: x.quantile(0.95)),
    #         Above20=("Spread", lambda x: (x > 20).sum()),
    #         Maximum=("Spread", "max"),
    #     )
    # )

    # print(hourly.to_string())

    # 5.2 Hourly spread analysis
    print("\nHOURLY SPREAD ANALYSIS")

    hourly = (
        df.assign(Hour=df["Time"].dt.hour)
        .groupby("Hour")
        .agg(
            Candles=("Spread", "size"),
            ZeroSpread=("Spread", lambda x: (x == 0).sum()),
            Median=("Spread", "median"),
            P95=("Spread", lambda x: x.quantile(0.95)),
            Above10=("Spread", lambda x: (x > 10).sum()),
            Above20=("Spread", lambda x: (x > 20).sum()),
            Maximum=("Spread", "max"),
        )
    )

    hourly["ZeroPercent"] = hourly["ZeroSpread"] / hourly["Candles"] * 100

    print(hourly.to_string())

    # 6. Time gaps
    timestamps = pd.to_datetime(df["Time"], errors="coerce")

    time_diff = timestamps.diff()

    gaps = time_diff[time_diff > pd.Timedelta(minutes=1)]

    report["time_gaps"] = len(gaps)

    print("\nTIME GAP ANALYSIS")
    print(f"Gaps longer than 1 minute: {len(gaps):,}")

    if not gaps.empty:
        print("\nLargest 10 time gaps:")

        largest_gaps = gaps.nlargest(10)

        for timestamp, gap in largest_gaps.items():
            print(f"{timestamps.iloc[timestamp]} | " f"Gap: {gap}")

    # 7. Yearly candle distribution
    print("\nYEARLY DISTRIBUTION")

    yearly = df.assign(Year=timestamps.dt.year).groupby("Year").size()

    report["yearly_distribution"] = yearly.to_dict()

    for year, count in yearly.items():
        print(f"{year}: {count:,} candles")

    # 8. Final status
    print("\n" + "=" * 55)
    print("QUALITY ANALYSIS COMPLETED")
    print("=" * 55)

    return report

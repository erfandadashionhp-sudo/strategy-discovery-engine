# Behavioral Discovery Engine (M1)

## Run against local data

From the repository root, activate the project virtual environment and run:

```bash
python -m src.behavioral_engine.cli --kind tick --input "C:/path/to/EURUSD_Ticks.csv"
python -m src.behavioral_engine.cli --kind candle --input "C:/path/to/EURUSD_M1.csv"
```

For a semicolon-delimited tick export, add `--separator ";"`. The tick reader processes
the source in chunks (default 500,000 rows), carries the unfinished minute across
chunk boundaries, and preserves tick direction across chunks. It writes analysis
outputs to `reports/behavioral/` by default. The resulting one-minute bars are
aggregated from midpoint (BID+ASK)/2 and include spread and tick imbalance.

## Python API

- `build_tick_features(ticks, rule="1min")`: in-memory BID/ASK aggregation.
- `build_candle_features(candles)`: normalized OHLC candle features.
- `classify_crowd_behavior(features)`: observable synchronized-activity labels.
- `discover_recurring_patterns(features, close, horizon=5)`: recurring feature
  signatures and forward outcome summaries. Quantile boundaries are fitted only
  on the initial training segment; the final horizon observations have no target.

## Outputs

- `behavioral_timeline.csv`: features and behavior labels for each minute.
- `pattern_occurrences.csv`: timestamped pattern IDs and forward outcomes.
- `pattern_summary.csv`: occurrence counts, mean/median forward return, hit rate,
  dispersion and a descriptive stability score, separated into train/later periods.

The word "herd-like" describes synchronized observable price/tick behavior. It
does not identify trader accounts or prove coordinated human behavior. Forward
returns are evaluation targets only, never current-time input features. Before
using results to construct strategies, preserve chronological train/validation/
holdout separation and include spread, slippage and execution costs.

## Tests

```bash
python -m unittest tests.test_behavioral_engine tests.test_streaming_ticks -v
```

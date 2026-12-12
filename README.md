# Strategy Discovery Engine

A modular research framework for generating, backtesting, validating, and ranking trading strategies.

## Phase 1 scope
- Load historical OHLCV bars from CSV exported by MetaTrader 5.
- Validate timestamps and OHLC consistency.
- Calculate a small, auditable indicator set.
- Define deterministic strategy rules.
- Run a basic bar-based backtest with spread/commission/slippage assumptions.
- Save every experiment and its metrics.
- Keep a chronological holdout period untouched.

This is a research prototype, not a live trading system. It does not place orders.

## Setup (Windows)
1. Install Python 3.11 or newer.
2. Extract this folder.
3. Open PowerShell in this folder.
4. Create an environment:
   `py -3.11 -m venv .venv`
5. Activate it:
   `.venv\Scripts\Activate.ps1`
6. Install dependencies:
   `python -m pip install --upgrade pip`
   `pip install -r requirements.txt`

## First run
Place your MT5-exported CSV at `data/raw/EURUSD_M5.csv`.

The first version expects semicolon-separated columns:

`Time;Open;High;Low;Close;TickVolume;Spread;RealVolume`

Then run:

`python -m src.main --input data/raw/EURUSD_M5.csv`

## Important research safeguards
- Never tune parameters on the final holdout set.
- Include realistic transaction costs.
- Avoid look-ahead bias: signals are calculated from completed bars and trades execute no earlier than the next bar.
- Record every tested configuration, not just winners.
- Treat a large number of tested variants as a multiple-testing risk.

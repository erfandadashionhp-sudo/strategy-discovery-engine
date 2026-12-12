import numpy as np
import pandas as pd


def run_backtest(
    df,
    signals,
    initial_balance=10_000.0,
    pip_size=0.0001,
    spread_pips=1.0,
    slippage_pips=0.2,
    commission_pips=0.0,
    lots=0.1,
    pip_value_per_lot=10.0,
):
    """
    Simplified bar-based backtest engine.

    Signals:
        1  = LONG
        0  = FLAT
       -1  = SHORT

    Signals are executed at the next candle Open.

    Trading costs are modeled as a total round-trip
    cost, split equally between entry and exit.
    """

    required = ["Time", "Open", "Close"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    if len(df) < 2 or len(df) != len(signals):
        raise ValueError("Invalid data or signal length.")

    numeric_params = [
        initial_balance,
        pip_size,
        spread_pips,
        slippage_pips,
        commission_pips,
        lots,
        pip_value_per_lot,
    ]

    if not np.isfinite(numeric_params).all():
        raise ValueError("Parameters must be finite numbers.")

    if initial_balance <= 0 or pip_size <= 0:
        raise ValueError("Balance and pip size must be positive.")

    if lots <= 0 or pip_value_per_lot <= 0:
        raise ValueError("Lot size and pip value must be positive.")

    if min(spread_pips, slippage_pips, commission_pips) < 0:
        raise ValueError("Trading costs cannot be negative.")

    if not df["Time"].is_monotonic_increasing:
        raise ValueError("Data must be sorted by time.")

    prices = df[["Open", "Close"]].to_numpy(dtype=float)

    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Invalid price values.")

    signal_values = (
        pd.to_numeric(pd.Series(signals), errors="coerce")
        .fillna(0)
        .to_numpy(dtype=float)
    )

    if not np.isin(signal_values, [-1, 0, 1]).all():
        raise ValueError("Signals must be -1, 0, or 1.")

    times = df["Time"].to_numpy()
    opens = prices[:, 0]
    closes = prices[:, 1]

    money_per_pip = lots * pip_value_per_lot

    total_cost_pips = spread_pips + 2 * slippage_pips + commission_pips

    entry_cost_pips = total_cost_pips / 2
    exit_cost_pips = total_cost_pips / 2

    balance = float(initial_balance)
    position = 0

    entry_price = 0.0
    entry_time = None
    entry_index = None

    trades = []
    equity_values = [initial_balance]

    def close_trade(exit_price, exit_time, exit_index):
        nonlocal balance, position

        if position == 0:
            return

        if position == 1:
            gross_pips = (exit_price - entry_price) / pip_size
            direction = "LONG"

        else:
            gross_pips = (entry_price - exit_price) / pip_size
            direction = "SHORT"

        net_pips = gross_pips - total_cost_pips

        gross_money = gross_pips * money_per_pip
        net_money = net_pips * money_per_pip

        # Entry cost was already deducted.
        # Deduct the remaining exit cost now.
        balance += gross_money - (exit_cost_pips * money_per_pip)

        trades.append(
            {
                "Direction": direction,
                "EntryTime": entry_time,
                "ExitTime": exit_time,
                "EntryPrice": entry_price,
                "ExitPrice": exit_price,
                "GrossPips": gross_pips,
                "CostPips": total_cost_pips,
                "NetPips": net_pips,
                "NetMoney": net_money,
                "BarsHeld": exit_index - entry_index,
            }
        )

        position = 0

    for i in range(1, len(df)):

        desired_position = int(signal_values[i - 1])

        # Close existing position if signal changes.
        if desired_position != position and position != 0:
            close_trade(opens[i], times[i], i)

        # Open new position if required.
        if desired_position != position and desired_position != 0:

            position = desired_position
            entry_price = opens[i]
            entry_time = times[i]
            entry_index = i

            # Deduct entry-side trading cost once.
            balance -= entry_cost_pips * money_per_pip

        # Calculate equity at current candle close.
        if position == 1:
            unrealized_pips = (closes[i] - entry_price) / pip_size

            equity = (
                balance
                + unrealized_pips * money_per_pip
                - exit_cost_pips * money_per_pip
            )

        elif position == -1:
            unrealized_pips = (entry_price - closes[i]) / pip_size

            equity = (
                balance
                + unrealized_pips * money_per_pip
                - exit_cost_pips * money_per_pip
            )

        else:
            equity = balance

        equity_values.append(equity)

    # Close any remaining position at the last candle close.
    if position != 0:
        close_trade(closes[-1], times[-1], len(df) - 1)

        # Replace the last marked-to-market equity
        # with the actual final balance.
        equity_values[-1] = balance

    trades_df = pd.DataFrame(trades)
    equity_curve = pd.Series(equity_values, name="Equity")

    drawdown_money = equity_curve.cummax() - equity_curve

    max_drawdown_money = float(drawdown_money.max())

    max_drawdown_percent = float((drawdown_money / equity_curve.cummax()).max() * 100)

    if trades_df.empty:

        summary = {
            "TotalTrades": 0,
            "WinningTrades": 0,
            "LosingTrades": 0,
            "WinRate": 0.0,
            "GrossPips": 0.0,
            "TradingCostsPips": 0.0,
            "NetPips": 0.0,
            "NetProfitMoney": 0.0,
            "ProfitFactor": 0.0,
            "FinalBalance": round(balance, 2),
            "MaxDrawdownMoney": round(max_drawdown_money, 2),
            "MaxDrawdownPips": round(max_drawdown_money / money_per_pip, 2),
            "MaxDrawdownPercent": round(max_drawdown_percent, 2),
        }

    else:

        net = trades_df["NetPips"]

        wins = net[net > 0]
        losses = net[net < 0]

        gross_profit = wins.sum()
        gross_loss = abs(losses.sum())

        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        summary = {
            "TotalTrades": len(trades_df),
            "WinningTrades": int((net > 0).sum()),
            "LosingTrades": int((net < 0).sum()),
            "WinRate": round((net > 0).mean() * 100, 2),
            "GrossPips": round(trades_df["GrossPips"].sum(), 2),
            "TradingCostsPips": round(trades_df["CostPips"].sum(), 2),
            "NetPips": round(net.sum(), 2),
            "NetProfitMoney": round(trades_df["NetMoney"].sum(), 2),
            "ProfitFactor": round(profit_factor, 3),
            "FinalBalance": round(balance, 2),
            "MaxDrawdownMoney": round(max_drawdown_money, 2),
            "MaxDrawdownPips": round(max_drawdown_money / money_per_pip, 2),
            "MaxDrawdownPercent": round(max_drawdown_percent, 2),
        }

    return {
        "summary": summary,
        "trades": trades_df,
        "equity_curve": equity_curve,
    }

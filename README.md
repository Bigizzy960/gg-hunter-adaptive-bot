# gg-hunter-adaptive-bot
#!/usr/bin/env python3
"""
Adaptive Forex Bot - safe starter edition
==========================================

Features:
- Reads historical OHLC data from a CSV file.
- Uses trend/pullback, RSI mean-reversion, and breakout strategies.
- Detects simple market regimes and selects a strategy accordingly.
- ATR-based stop loss and take profit.
- Risk-based position sizing with daily loss and drawdown limits.
- Backtesting with spread/slippage assumptions.
- Paper signal mode (no broker connection and no live orders).

CSV columns required:
    timestamp, open, high, low, close
Optional:
    volume

Example:
    python adaptive_forex_bot.py --mode backtest --csv EURUSD_H1.csv

Pydroid 3:
    Install pandas and numpy if not already installed:
        pip install pandas numpy

This file does NOT connect to a broker or place live trades.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Any

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Missing packages. Install them with: pip install pandas numpy")
    raise


# --------------------------- CONFIGURATION ---------------------------

@dataclass
class Config:
    starting_balance: float = 1000.0
    risk_per_trade: float = 0.005       # 0.5% equity risk per trade
    max_daily_loss: float = 0.02        # stop new entries after -2% day
    max_total_drawdown: float = 0.10    # stop after 10% peak-to-equity drawdown
    max_trades_per_day: int = 4
    max_open_positions: int = 1

    atr_period: int = 14
    fast_ema: int = 20
    slow_ema: int = 50
    rsi_period: int = 14
    breakout_period: int = 20

    stop_atr: float = 1.5
    reward_risk: float = 2.0
    spread_pips: float = 1.2
    slippage_pips: float = 0.2
    pip_size: float = 0.0001            # set 0.01 for most JPY pairs
    pip_value_per_lot: float = 10.0      # approximate USD pip value for standard lot
    lot_size: float = 100000.0
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 5.0

    allow_short: bool = True
    allow_long: bool = True


@dataclass
class Position:
    direction: int                  # +1 long, -1 short
    entry: float
    stop: float
    target: float
    lots: float
    entry_time: Any
    risk_cash: float


# --------------------------- INDICATORS -----------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    return result.fillna(50)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    previous_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def prepare_data(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    if "timestamp" not in df.columns:
        if "time" in df.columns:
            df["timestamp"] = df["time"]
        elif "date" in df.columns:
            df["timestamp"] = df["date"]
        else:
            df["timestamp"] = np.arange(len(df))

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(df) < max(cfg.slow_ema, cfg.atr_period, cfg.breakout_period) + 5:
        raise ValueError("Not enough candles. Please provide at least 100 OHLC rows.")

    df["ema_fast"] = ema(df["close"], cfg.fast_ema)
    df["ema_slow"] = ema(df["close"], cfg.slow_ema)
    df["rsi"] = rsi(df["close"], cfg.rsi_period)
    df["atr"] = atr(df, cfg.atr_period)
    df["break_high"] = df["high"].rolling(cfg.breakout_period).max().shift(1)
    df["break_low"] = df["low"].rolling(cfg.breakout_period).min().shift(1)

    # Simple trend-strength / regime labels.
    df["ema_gap"] = (df["ema_fast"] - df["ema_slow"]).abs()
    df["regime"] = np.where(
        df["ema_gap"] > df["atr"] * 0.25,
        "trend",
        "range",
    )
    df["regime"] = np.where(df["atr"] <= 0, "unknown", df["regime"])
    return df


# ---------------------------- STRATEGY ------------------------------

def choose_signal(row: pd.Series, previous: Optional[pd.Series] = None) -> int:
    """
    Returns:
       +1 = buy
       -1 = sell
        0 = no trade

    Signals are evaluated on a completed candle. Backtest entry is next candle.
    """
    needed = ["atr", "ema_fast", "ema_slow", "rsi"]
    if any(pd.isna(row.get(k)) for k in needed):
        return 0

    close = float(row["close"])
    fast = float(row["ema_fast"])
    slow = float(row["ema_slow"])
    rsi_value = float(row["rsi"])
    regime = row.get("regime", "unknown")

    # Strategy A: trend pullback.
    if regime == "trend":
        if fast > slow and close > slow and 42 <= rsi_value <= 60:
            return 1
        if fast < slow and close < slow and 40 <= rsi_value <= 58:
            return -1

    # Strategy B: range mean-reversion.
    if regime == "range":
        if rsi_value <= 30:
            return 1
        if rsi_value >= 70:
            return -1

    # Strategy C: confirmed close beyond prior rolling range.
    high_level = row.get("break_high")
    low_level = row.get("break_low")
    if pd.notna(high_level) and close > float(high_level) and fast > slow:
        return 1
    if pd.notna(low_level) and close < float(low_level) and fast < slow:
        return -1

    # Strategy D: basic candle rejection / price action.
    candle_range = float(row["high"] - row["low"])
    if candle_range > 0:
        body = abs(close - float(row["open"]))
        lower_wick = min(float(row["open"]), close) - float(row["low"])
        upper_wick = float(row["high"]) - max(float(row["open"]), close)
        if lower_wick > body * 1.8 and rsi_value < 45:
            return 1
        if upper_wick > body * 1.8 and rsi_value > 55:
            return -1

    return 0


# ------------------------- RISK MANAGEMENT --------------------------

def round_lots(lots: float, cfg: Config) -> float:
    if not math.isfinite(lots) or lots < cfg.min_lot:
        return 0.0
    lots = min(lots, cfg.max_lot)
    steps = math.floor(lots / cfg.lot_step + 1e-9)
    return round(steps * cfg.lot_step, 2)


def calculate_lots(
    equity: float,
    entry: float,
    stop: float,
    cfg: Config,
) -> float:
    risk_cash = equity * cfg.risk_per_trade
    stop_pips = abs(entry - stop) / cfg.pip_size
    if stop_pips <= 0 or not math.isfinite(stop_pips):
        return 0.0

    pip_value = cfg.pip_value_per_lot
    raw_lots = risk_cash / (stop_pips * pip_value)
    return round_lots(raw_lots, cfg)


def pip_cost_price(cfg: Config) -> float:
    return (cfg.spread_pips + cfg.slippage_pips) * cfg.pip_size


# ----------------------------- BACKTEST -----------------------------

def backtest(df: pd.DataFrame, cfg: Config) -> Dict[str, Any]:
    balance = cfg.starting_balance
    equity_peak = balance
    daily_start = balance
    current_day = None
    daily_trades = 0
    position: Optional[Position] = None
    trades: List[Dict[str, Any]] = []
    equity_curve: List[float] = []
    daily_halted = False
    drawdown_halted = False

    costs = pip_cost_price(cfg)

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        timestamp = row["timestamp"]

        try:
            day_key = pd.to_datetime(timestamp).date()
        except Exception:
            day_key = i // 24

        if current_day != day_key:
            current_day = day_key
            daily_start = balance
            daily_trades = 0
            daily_halted = False

        # Manage an existing position using current candle OHLC.
        if position is not None:
            exit_price = None
            exit_reason = None

            # Conservative assumption: if both stop and target are touched,
            # assume stop was hit first.
            if position.direction == 1:
                if float(row["low"]) <= position.stop:
                    exit_price, exit_reason = position.stop, "stop"
                elif float(row["high"]) >= position.target:
                    exit_price, exit_reason = position.target, "target"
            else:
                if float(row["high"]) >= position.stop:
                    exit_price, exit_reason = position.stop, "stop"
                elif float(row["low"]) <= position.target:
                    exit_price, exit_reason = position.target, "target"

            if exit_price is not None:
                # Add round-trip spread/slippage approximation.
                exit_price -= position.direction * costs
                price_change = (exit_price - position.entry) * position.direction
                pips = price_change / cfg.pip_size
                profit = pips * cfg.pip_value_per_lot * position.lots
                balance += profit

                trades.append({
                    "entry_time": position.entry_time,
                    "exit_time": timestamp,
                    "direction": "long" if position.direction == 1 else "short",
                    "entry": position.entry,
                    "exit": exit_price,
                    "lots": position.lots,
                    "pips": pips,
                    "profit": profit,
                    "reason": exit_reason,
                    "balance": balance,
                })
                position = None

        equity_peak = max(equity_peak, balance)
        drawdown = (equity_peak - balance) / equity_peak if equity_peak > 0 else 0
        daily_loss = (daily_start - balance) / daily_start if daily_start > 0 else 0
        if drawdown >= cfg.max_total_drawdown:
            drawdown_halted = True
        if daily_loss >= cfg.max_daily_loss:
            daily_halted = True

        equity_curve.append(balance)

        # Entry: signal on previous completed candle, enter at current open.
        if (
            position is None
            and not daily_halted
            and not drawdown_halted
            and daily_trades < cfg.max_trades_per_day
        ):
            signal = choose_signal(prev, df.iloc[i - 2] if i >= 2 else None)
            if signal == 1 and not cfg.allow_long:
                signal = 0
            if signal == -1 and not cfg.allow_short:
                signal = 0

            if signal:
                entry = float(row["open"]) + signal * costs
                atr_value = float(prev["atr"])
                if not math.isfinite(atr_value) or atr_value <= 0:
                    continue

                stop_distance = atr_value * cfg.stop_atr
                stop = entry - signal * stop_distance
                target = entry + signal * stop_distance * cfg.reward_risk
                lots = calculate_lots(balance, entry, stop, cfg)

                if lots > 0:
                    position = Position(
                        direction=signal,
                        entry=entry,
                        stop=stop,
                        target=target,
                        lots=lots,
                        entry_time=timestamp,
                        risk_cash=balance * cfg.risk_per_trade,
                    )
                    daily_trades += 1

    # Close any remaining position at the final close.
    if position is not None:
        last = df.iloc[-1]
        exit_price = float(last["close"]) - position.direction * costs
        pips = ((exit_price - position.entry) * position.direction) / cfg.pip_size
        profit = pips * cfg.pip_value_per_lot * position.lots
        balance += profit
        trades.append({
            "entry_time": position.entry_time,
            "exit_time": last["timestamp"],
            "direction": "long" if position.direction == 1 else "short",
            "entry": position.entry,
            "exit": exit_price,
            "lots": position.lots,
            "pips": pips,
            "profit": profit,
            "reason": "end_of_data",
            "balance": balance,
        })

    trade_df = pd.DataFrame(trades)
    total_return = (balance - cfg.starting_balance) / cfg.starting_balance * 100
    if len(trade_df):
        wins = int((trade_df["profit"] > 0).sum())
        win_rate = wins / len(trade_df) * 100
        gross_profit = trade_df.loc[trade_df["profit"] > 0, "profit"].sum()
        gross_loss = abs(trade_df.loc[trade_df["profit"] < 0, "profit"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        max_loss_streak = 0
        streak = 0
        for p in trade_df["profit"]:
            if p < 0:
                streak += 1
                max_loss_streak = max(max_loss_streak, streak)
            else:
                streak = 0
    else:
        win_rate = 0.0
        profit_factor = 0.0
        max_loss_streak = 0

    results = {
        "starting_balance": cfg.starting_balance,
        "ending_balance": balance,
        "net_profit": balance - cfg.starting_balance,
        "return_pct": total_return,
        "trades": len(trade_df),
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "max_loss_streak": max_loss_streak,
        "halted_by_risk": daily_halted or drawdown_halted,
        "drawdown_halted": drawdown_halted,
        "trade_log": trade_df,
    }
    return results


# ---------------------------- PAPER MODE ----------------------------

def paper_signals(df: pd.DataFrame, cfg: Config, count: int = 20) -> None:
    """Print recent signals only. Does not submit orders."""
    recent = df.tail(count)
    print("\nRecent completed-candle signals (paper / no orders):")
    print("-" * 72)
    for _, row in recent.iterrows():
        signal = choose_signal(row)
        label = "BUY" if signal == 1 else "SELL" if signal == -1 else "WAIT"
        atr_value = row.get("atr", float("nan"))
        print(
            f"{row['timestamp']} | {label:4s} | close={row['close']:.5f} "
            f"| RSI={row['rsi']:.1f} | ATR={atr_value:.5f} "
            f"| regime={row.get('regime', 'unknown')}"
        )


# ------------------------------- CLI --------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Adaptive Forex Bot - backtest and paper signals")
    parser.add_argument("--mode", choices=["backtest", "paper"], default="backtest")
    parser.add_argument("--csv", required=True, help="Path to OHLC CSV file")
    parser.add_argument("--balance", type=float, default=1000.0)
    parser.add_argument("--risk", type=float, default=0.005, help="Risk fraction per trade; default 0.005 = 0.5%%")
    parser.add_argument("--pip-size", type=float, default=0.0001, help="Use 0.01 for most JPY pairs")
    parser.add_argument("--spread", type=float, default=1.2, help="Spread in pips")
    parser.add_argument("--slippage", type=float, default=0.2, help="Slippage in pips")
    parser.add_argument("--output", default="backtest_trades.csv", help="Trade log output filename")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    csv_path = Path(args.csv)

    if not csv_path.exists():
        print(f"CSV file not found: {csv_path}")
        sys.exit(1)

    cfg = Config(
        starting_balance=args.balance,
        risk_per_trade=args.risk,
        pip_size=args.pip_size,
        spread_pips=args.spread,
        slippage_pips=args.slippage,
    )

    try:
        raw = pd.read_csv(csv_path)
        df = prepare_data(raw, cfg)
    except Exception as exc:
        print(f"Could not load/prepare CSV: {exc}")
        sys.exit(1)

    print(f"Loaded {len(df)} candles from {csv_path}")
    print(f"Risk per trade: {cfg.risk_per_trade * 100:.2f}%")
    print("Mode:", args.mode)

    if args.mode == "paper":
        paper_signals(df, cfg)
        return

    result = backtest(df, cfg)
    print("\n========== BACKTEST RESULTS ==========")
    print(f"Starting balance : {result['starting_balance']:.2f}")
    print(f"Ending balance  : {result['ending_balance']:.2f}")
    print(f"Net profit      : {result['net_profit']:.2f}")
    print(f"Return          : {result['return_pct']:.2f}%")
    print(f"Trades          : {result['trades']}")
    print(f"Win rate        : {result['win_rate_pct']:.2f}%")
    print(f"Profit factor   : {result['profit_factor']:.2f}")
    print(f"Max loss streak : {result['max_loss_streak']}")
    print(f"Risk halt       : {result['halted_by_risk']}")
    print(f"Max DD halt     : {result['drawdown_halted']}")

    trade_log = result["trade_log"]
    if not trade_log.empty:
        output_path = Path(args.output)
        trade_log.to_csv(output_path, index=False)
        print(f"Trade log saved : {output_path.resolve()}")
    else:
        print("No trades were generated. Try another timeframe or more historical candles.")


if __name__ == "__main__":
    main()

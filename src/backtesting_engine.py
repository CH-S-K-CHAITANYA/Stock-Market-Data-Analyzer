# ============================================================
# src/backtesting_engine.py — Automated Backtesting Engine
# Stock Market Data Analyzer
# ============================================================
"""
Backtesting = simulating a trading strategy on HISTORICAL data
to evaluate how it would have performed BEFORE risking real money.

This engine implements the Moving Average Crossover strategy:
  BUY  when 20-day MA crosses ABOVE 50-day MA (Golden Cross)
  SELL when 20-day MA crosses BELOW 50-day MA (Death Cross)

Tracks:
  - Portfolio value over time
  - Individual trade profit/loss
  - Win rate, total return, Sharpe ratio
  - Comparison against Buy-and-Hold benchmark

DISCLAIMER: Past performance does not guarantee future results.
"""

import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")
from utils import get_logger, load_config

logger = get_logger("backtesting")
cfg    = load_config()

INITIAL_CAPITAL = cfg["backtesting"]["initial_capital"]
COMMISSION      = cfg["backtesting"]["commission"]


# ─────────────────────────────────────────────────────────────
# 1. Generate Signals
# ─────────────────────────────────────────────────────────────
def generate_signals(df: pd.DataFrame, short: int = 20, long: int = 50) -> pd.DataFrame:
    """
    Adds SMA columns and BUY/SELL signals to the DataFrame.
    """
    df = df.copy()
    df[f"SMA{short}"]  = df["Close"].rolling(short).mean()
    df[f"SMA{long}"]   = df["Close"].rolling(long).mean()
    df["Position"]     = np.where(df[f"SMA{short}"] > df[f"SMA{long}"], 1, 0)
    df["Signal"]       = df["Position"].diff().fillna(0).astype(int)
    df.dropna(inplace=True)
    return df


# ─────────────────────────────────────────────────────────────
# 2. Portfolio Simulation
# ─────────────────────────────────────────────────────────────
def simulate_portfolio(df: pd.DataFrame, initial_capital: float = INITIAL_CAPITAL,
                       commission: float = COMMISSION) -> pd.DataFrame:
    """
    Simulates portfolio value over time given BUY/SELL signals.

    Logic:
      - Start with all cash, no shares held
      - On BUY  signal: spend all cash on shares (minus commission)
      - On SELL signal: sell all shares (minus commission)
      - Track daily portfolio value = cash + (shares * close price)
    """
    if "Signal" not in df.columns:
        raise ValueError("Run generate_signals() first to add Signal column")

    portfolio = df.copy()
    cash      = initial_capital
    shares    = 0
    trades    = []
    entry_price = None

    for idx, row in portfolio.iterrows():
        signal = row["Signal"]
        price  = row["Close"]

        if signal == 1 and cash > 0:          # BUY
            shares_bought  = cash / (price * (1 + commission))
            fee            = cash * commission
            shares         = shares_bought
            cash           = 0
            entry_price    = price
            trades.append({
                "date":   idx, "type": "BUY",
                "price":  price, "shares": shares,
                "fee":    fee, "cash_after": cash,
            })
            logger.debug("BUY  @ %.2f on %s", price, idx.date())

        elif signal == -1 and shares > 0:     # SELL
            proceeds   = shares * price * (1 - commission)
            fee        = shares * price * commission
            pnl        = proceeds - (shares * entry_price) if entry_price else 0
            cash       = proceeds
            trades.append({
                "date":   idx, "type": "SELL",
                "price":  price, "shares": shares,
                "fee":    fee, "cash_after": cash, "pnl": pnl,
            })
            logger.debug("SELL @ %.2f on %s  PnL=%.2f", price, idx.date(), pnl)
            shares = 0
            entry_price = None

        portfolio.at[idx, "Cash"]            = cash
        portfolio.at[idx, "Shares"]          = shares
        portfolio.at[idx, "PortfolioValue"]  = cash + shares * price

    # If still holding at end, mark current market value
    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    return portfolio, trades_df


# ─────────────────────────────────────────────────────────────
# 3. Buy-and-Hold Benchmark
# ─────────────────────────────────────────────────────────────
def buy_and_hold(df: pd.DataFrame, initial_capital: float = INITIAL_CAPITAL,
                 commission: float = COMMISSION) -> pd.Series:
    """
    Simulates buying and holding from the first available date.
    """
    first_price = df["Close"].iloc[0]
    shares      = (initial_capital / first_price) * (1 - commission)
    return df["Close"] * shares


# ─────────────────────────────────────────────────────────────
# 4. Performance Metrics
# ─────────────────────────────────────────────────────────────
def compute_metrics(
    portfolio_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    bh_series: pd.Series,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict:
    """
    Computes comprehensive strategy performance metrics.
    """
    port_values = portfolio_df["PortfolioValue"].dropna()
    final_val   = float(port_values.iloc[-1])
    total_ret   = (final_val - initial_capital) / initial_capital

    # Daily returns of strategy
    daily_ret    = port_values.pct_change().dropna()
    annualised   = float(daily_ret.mean() * 252)
    vol          = float(daily_ret.std() * np.sqrt(252))
    sharpe       = float(annualised / (vol + 1e-9))

    # Max drawdown
    roll_max     = port_values.cummax()
    drawdown     = (port_values - roll_max) / roll_max
    max_dd       = float(drawdown.min())

    # Buy-and-Hold comparison
    bh_final     = float(bh_series.iloc[-1])
    bh_ret       = (bh_final - initial_capital) / initial_capital

    # Trade analysis
    if not trades_df.empty:
        sell_trades  = trades_df[trades_df["type"] == "SELL"]
        winning_trades = sell_trades[sell_trades.get("pnl", pd.Series(dtype=float)) > 0] if "pnl" in sell_trades.columns else pd.DataFrame()
        total_trades = len(sell_trades)
        win_rate     = len(winning_trades) / total_trades if total_trades > 0 else 0
        total_fees   = float(trades_df["fee"].sum()) if "fee" in trades_df.columns else 0
    else:
        total_trades, win_rate, total_fees = 0, 0.0, 0.0

    return {
        "initial_capital":        round(initial_capital, 2),
        "final_portfolio_value":  round(final_val, 2),
        "total_return_pct":       round(total_ret * 100, 2),
        "annualised_return_pct":  round(annualised * 100, 2),
        "annualised_volatility_pct": round(vol * 100, 2),
        "sharpe_ratio":           round(sharpe, 4),
        "max_drawdown_pct":       round(max_dd * 100, 2),
        "total_trades":           int(total_trades),
        "win_rate_pct":           round(win_rate * 100, 1),
        "total_commission_paid":  round(total_fees, 2),
        "buy_hold_return_pct":    round(bh_ret * 100, 2),
        "alpha_vs_buyhold_pct":   round((total_ret - bh_ret) * 100, 2),
    }


# ─────────────────────────────────────────────────────────────
# 5. Full Backtest Runner
# ─────────────────────────────────────────────────────────────
def run_backtest(
    df: pd.DataFrame,
    ticker: str = "STOCK",
    short_window: int = 20,
    long_window: int  = 50,
    initial_capital: float = INITIAL_CAPITAL,
    commission: float = COMMISSION,
) -> dict:
    """
    End-to-end backtest runner.  Returns all results needed for
    visualisation and reporting.
    """
    logger.info("Running backtest for %s | SMA(%d,%d) | Capital=$%s",
                ticker, short_window, long_window, f"{initial_capital:,.0f}")

    signal_df  = generate_signals(df, short_window, long_window)
    port_df, trades_df = simulate_portfolio(signal_df, initial_capital, commission)
    bh_series  = buy_and_hold(signal_df, initial_capital, commission)
    metrics    = compute_metrics(port_df, trades_df, bh_series, initial_capital)

    logger.info("[%s] Total return: %.2f%% | Buy&Hold: %.2f%% | Alpha: %.2f%%",
                ticker, metrics["total_return_pct"],
                metrics["buy_hold_return_pct"],
                metrics["alpha_vs_buyhold_pct"])

    return {
        "ticker":         ticker,
        "signal_df":      signal_df,
        "portfolio_df":   port_df,
        "trades_df":      trades_df,
        "bh_series":      bh_series,
        "metrics":        metrics,
    }


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, json
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from data_fetcher import fetch_stock_data
    from data_cleaner  import clean_stock_data

    df     = clean_stock_data(fetch_stock_data("AAPL", "2020-01-01", "2024-01-01"), "AAPL")
    result = run_backtest(df, "AAPL")

    print("\n── BACKTEST METRICS ─────────────────────────────")
    print(json.dumps(result["metrics"], indent=2))

    print("\n── SAMPLE TRADES ────────────────────────────────")
    if not result["trades_df"].empty:
        print(result["trades_df"].head(10).to_string(index=False))
    else:
        print("No trades executed.")

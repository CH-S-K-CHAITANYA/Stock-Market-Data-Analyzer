# ============================================================
# src/moving_average.py — Moving Average Analysis
# Stock Market Data Analyzer
# ============================================================
"""
Calculates and interprets Simple + Exponential Moving Averages.
Also generates BUY/SELL crossover signals used by the backtesting engine.

WHAT IS A MOVING AVERAGE?
  A moving average smooths out daily price noise by averaging
  the last N closing prices.  When a shorter-window MA crosses
  above a longer-window MA, it signals upward momentum — often
  used as a buy signal.  The reverse is a sell signal.

  Short MA (20-day) reacts quickly → sensitive
  Long  MA (50-day) reacts slowly  → stable trend filter
"""

import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
from utils import get_logger

logger = get_logger("moving_average")


# ─────────────────────────────────────────────────────────────
# 1. Simple Moving Averages
# ─────────────────────────────────────────────────────────────
def add_sma(df: pd.DataFrame, windows: list = [20, 50, 200]) -> pd.DataFrame:
    """Add Simple Moving Average columns to the DataFrame."""
    df = df.copy()
    for w in windows:
        df[f"SMA{w}"] = df["Close"].rolling(window=w, min_periods=1).mean()
    logger.info("Added SMA windows: %s", windows)
    return df


# ─────────────────────────────────────────────────────────────
# 2. Exponential Moving Averages
# ─────────────────────────────────────────────────────────────
def add_ema(df: pd.DataFrame, spans: list = [12, 26, 50]) -> pd.DataFrame:
    """Add Exponential Moving Average columns."""
    df = df.copy()
    for s in spans:
        df[f"EMA{s}"] = df["Close"].ewm(span=s, adjust=False).mean()
    logger.info("Added EMA spans: %s", spans)
    return df


# ─────────────────────────────────────────────────────────────
# 3. Crossover Signal Generator
# ─────────────────────────────────────────────────────────────
def generate_crossover_signals(
    df: pd.DataFrame,
    short_col: str = "SMA20",
    long_col:  str = "SMA50",
) -> pd.DataFrame:
    """
    Generates BUY (+1) and SELL (-1) signals based on MA crossovers.

    Signal logic:
      +1 (BUY)  — short MA crosses ABOVE long MA (Golden Cross)
      -1 (SELL) — short MA crosses BELOW long MA (Death Cross)
       0 (HOLD) — no crossover

    Returns the DataFrame with an added 'Signal' column.
    """
    df = df.copy()

    if short_col not in df.columns or long_col not in df.columns:
        raise ValueError(f"Columns {short_col} and/or {long_col} not found. Run add_sma() first.")

    # 1 = short above long, 0 = short below long
    df["Position"] = np.where(df[short_col] > df[long_col], 1, 0)

    # Diff of Position: +1 = just crossed up, -1 = just crossed down
    df["Signal"] = df["Position"].diff().fillna(0).astype(int)

    buy_dates  = df[df["Signal"] ==  1].index
    sell_dates = df[df["Signal"] == -1].index

    logger.info("Crossover signals: %d BUY, %d SELL events", len(buy_dates), len(sell_dates))
    return df


# ─────────────────────────────────────────────────────────────
# 4. Golden/Death Cross Summary
# ─────────────────────────────────────────────────────────────
def crossover_events(df: pd.DataFrame, signal_col: str = "Signal") -> dict:
    """Returns lists of golden-cross and death-cross dates."""
    buy_events  = df[df[signal_col] ==  1].index.tolist()
    sell_events = df[df[signal_col] == -1].index.tolist()
    return {
        "golden_cross_dates": [str(d.date()) for d in buy_events],
        "death_cross_dates":  [str(d.date()) for d in sell_events],
        "total_buy_signals":  len(buy_events),
        "total_sell_signals": len(sell_events),
    }


# ─────────────────────────────────────────────────────────────
# 5. Current Trend Interpretation
# ─────────────────────────────────────────────────────────────
def interpret_trend(df: pd.DataFrame) -> dict:
    """
    Returns a human-readable trend interpretation based on the
    most recent MA relationships.
    """
    last = df.dropna().iloc[-1]
    close = last["Close"]

    trend_flags = {}

    for col in ["SMA20", "SMA50", "SMA200"]:
        if col in df.columns:
            trend_flags[f"above_{col}"] = bool(close > last[col])

    # Overall trend interpretation
    if trend_flags.get("above_SMA200") and trend_flags.get("above_SMA50"):
        direction = "STRONG UPTREND"
        note = "Price is above both 50-day and 200-day MAs — bullish."
    elif trend_flags.get("above_SMA200"):
        direction = "MILD UPTREND"
        note = "Price is above 200-day MA but below 50-day MA — watch for pullback."
    elif not trend_flags.get("above_SMA200") and not trend_flags.get("above_SMA50"):
        direction = "DOWNTREND"
        note = "Price is below both 50-day and 200-day MAs — bearish."
    else:
        direction = "SIDEWAYS / UNCLEAR"
        note = "Mixed MA signals — no strong trend confirmed."

    return {
        "current_close":    round(float(close), 4),
        "trend_direction":  direction,
        "note":             note,
        **trend_flags,
    }


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))

    from data_fetcher import fetch_stock_data
    from data_cleaner  import clean_stock_data
    import json

    raw   = fetch_stock_data("AAPL", "2022-01-01", "2024-01-01")
    clean = clean_stock_data(raw, "AAPL")
    df    = add_sma(clean)
    df    = add_ema(df)
    df    = generate_crossover_signals(df)

    print(df[["Close", "SMA20", "SMA50", "EMA12", "Signal"]].tail(10))
    print()
    print(json.dumps(crossover_events(df), indent=2))
    print()
    print(json.dumps(interpret_trend(df), indent=2))

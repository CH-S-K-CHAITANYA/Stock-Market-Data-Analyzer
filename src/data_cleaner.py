# ============================================================
# src/data_cleaner.py — Data Cleaning & Validation
# Stock Market Data Analyzer
# ============================================================
"""
Cleans raw OHLCV data:
  1. Removes duplicate dates
  2. Fills / drops missing values (NaN)
  3. Validates OHLCV integrity  (e.g. High >= Low)
  4. Detects and caps extreme outliers
  5. Ensures a clean BusinessDay DatetimeIndex
  6. Returns a standardised DataFrame ready for feature engineering

WHY CLEANING MATTERS IN FINANCE:
  Raw market data often contains corporate action artifacts, API glitches,
  split-unadjusted prices, and weekends/holidays.  Dirty data flows straight
  into charts and models, silently corrupting results.  Clean first — always.
"""

import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

from utils import get_logger, load_config, PROJECT_ROOT

logger = get_logger("data_cleaner")
cfg    = load_config()


# ─────────────────────────────────────────────────────────────
# 1. Main Cleaner
# ─────────────────────────────────────────────────────────────
def clean_stock_data(df: pd.DataFrame, ticker: str = "STOCK") -> pd.DataFrame:
    """
    Full cleaning pipeline for a single ticker DataFrame.

    Returns a clean copy — original df is never modified.
    """
    logger.info("[%s] Starting data cleaning pipeline (%d rows)", ticker, len(df))
    df = df.copy()

    df = _standardise_columns(df)
    df = _ensure_datetime_index(df)
    df = _remove_duplicates(df)
    df = _handle_missing_values(df)
    df = _validate_ohlcv_integrity(df, ticker)
    df = _cap_outliers(df, ticker)
    df = _sort_index(df)

    logger.info("[%s] Cleaning complete → %d rows remain", ticker, len(df))
    return df


def clean_multiple(stocks: dict) -> dict:
    """Apply clean_stock_data to every ticker in a dict."""
    return {ticker: clean_stock_data(df, ticker) for ticker, df in stocks.items()}


# ─────────────────────────────────────────────────────────────
# 2. Step-by-step helpers
# ─────────────────────────────────────────────────────────────
def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename columns to a consistent set:
      Open | High | Low | Close | Volume
    Handles yfinance's occasional 'Adj Close' addition.
    """
    # Normalise column names: strip whitespace, title-case
    df.columns = [str(c).strip().title() for c in df.columns]

    rename_map = {
        "Adj Close": "Close",
        "Adjusted Close": "Close",
        "Closing Price": "Close",
        "Turnover": "Volume",
    }
    df.rename(columns=rename_map, inplace=True)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after rename: {missing}")

    return df[required]


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the index to DatetimeIndex with UTC removed (tz-naive)."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    return df


def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate date rows, keeping the last occurrence."""
    n_before = len(df)
    df = df[~df.index.duplicated(keep="last")]
    dropped = n_before - len(df)
    if dropped > 0:
        logger.warning("Dropped %d duplicate date rows", dropped)
    return df


def _handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy:
      - Volume NaN  → fill with 0 (no trade recorded)
      - Price NaN   → forward-fill (carry last known price), then back-fill
      - Rows still NaN after both fills → drop
    """
    # Fill volume gaps
    df["Volume"] = df["Volume"].fillna(0)

    price_cols = ["Open", "High", "Low", "Close"]
    n_missing_before = df[price_cols].isna().sum().sum()

    if n_missing_before > 0:
        logger.warning("Found %d missing price values — applying forward + back fill", n_missing_before)
        df[price_cols] = df[price_cols].ffill().bfill()

    # Drop any rows that are still all-NaN
    df.dropna(subset=price_cols, how="all", inplace=True)
    return df


def _validate_ohlcv_integrity(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Enforce:
      High  >= Open, Close
      Low   <= Open, Close
      Close >  0
      Volume >= 0
    Rows violating these are logged and removed.
    """
    mask = (
        (df["High"] >= df["Close"]) &
        (df["High"] >= df["Open"])  &
        (df["Low"]  <= df["Close"]) &
        (df["Low"]  <= df["Open"])  &
        (df["Close"] > 0)           &
        (df["Volume"] >= 0)
    )
    n_bad = (~mask).sum()
    if n_bad > 0:
        logger.warning("[%s] Removing %d rows with invalid OHLCV relationships", ticker, n_bad)
        df = df[mask]
    return df


def _cap_outliers(df: pd.DataFrame, ticker: str, z_thresh: float = 6.0) -> pd.DataFrame:
    """
    Cap extreme single-day Close price changes.
    Uses Z-score on daily log returns; z_thresh=6 means >6 standard deviations.
    This catches data-entry errors, split artifacts, etc. without removing valid
    high-volatility days like flash crashes.
    """
    log_ret = np.log(df["Close"] / df["Close"].shift(1)).dropna()
    z_scores = (log_ret - log_ret.mean()) / (log_ret.std() + 1e-9)
    outlier_dates = z_scores[z_scores.abs() > z_thresh].index

    if len(outlier_dates) > 0:
        logger.warning("[%s] %d extreme outlier rows detected (|Z| > %s) — flagging only",
                       ticker, len(outlier_dates), z_thresh)
        # We flag but do NOT remove — real crashes do happen.
        # The flag column lets downstream code decide.
        df["IsOutlier"] = df.index.isin(outlier_dates)
    else:
        df["IsOutlier"] = False

    return df


def _sort_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure chronological order."""
    return df.sort_index()


# ─────────────────────────────────────────────────────────────
# 3. Cleaning Summary Report
# ─────────────────────────────────────────────────────────────
def cleaning_summary(df: pd.DataFrame, ticker: str = "STOCK") -> dict:
    """Returns a dict of quality metrics after cleaning."""
    return {
        "ticker":           ticker,
        "rows":             len(df),
        "date_start":       str(df.index.min().date()),
        "date_end":         str(df.index.max().date()),
        "missing_pct":      round(df.isna().sum().sum() / df.size * 100, 3),
        "outlier_rows":     int(df["IsOutlier"].sum()) if "IsOutlier" in df.columns else 0,
        "min_close":        round(df["Close"].min(), 4),
        "max_close":        round(df["Close"].max(), 4),
        "avg_daily_volume": int(df["Volume"].mean()),
    }


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

    from data_fetcher import fetch_stock_data

    raw = fetch_stock_data("AAPL", "2023-01-01", "2024-01-01")
    clean = clean_stock_data(raw, "AAPL")
    print(clean.tail())
    print()
    import json
    print(json.dumps(cleaning_summary(clean, "AAPL"), indent=2))

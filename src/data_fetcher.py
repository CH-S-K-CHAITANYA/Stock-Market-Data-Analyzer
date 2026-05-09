# ============================================================
# src/data_fetcher.py — Stock Data Fetcher
# Stock Market Data Analyzer
# ============================================================
"""
Fetches historical OHLCV stock data from Yahoo Finance (yfinance).
Falls back to CSV files if network is unavailable or rate-limited.
Saves raw data to data/raw/<TICKER>.csv for the ETL pipeline.

OHLCV = Open, High, Low, Close, Volume
"""

import os
import time
import json
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

from utils import get_logger, load_config, ensure_directories, PROJECT_ROOT

logger = get_logger("data_fetcher")
cfg = load_config()


# ─────────────────────────────────────────────────────────────
# 1. Primary Fetch via yfinance
# ─────────────────────────────────────────────────────────────
def fetch_stock_data(
    ticker: str,
    start: str = None,
    end: str = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    Download daily OHLCV data for a single ticker from Yahoo Finance.

    Parameters
    ----------
    ticker : str   — e.g. 'AAPL'
    start  : str   — 'YYYY-MM-DD'  (defaults to config)
    end    : str   — 'YYYY-MM-DD'  (defaults to config)
    save   : bool  — persist raw CSV to data/raw/

    Returns
    -------
    pd.DataFrame with DatetimeIndex and columns [Open, High, Low, Close, Volume]
    """
    start = start or cfg["stocks"]["default_start"]
    end   = end   or cfg["stocks"]["default_end"]
    ticker = ticker.upper().strip()

    raw_dir = PROJECT_ROOT / cfg["etl"]["raw_data_path"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / f"{ticker}.csv"

    # ── Try yfinance ──────────────────────────────────────────
    if YFINANCE_AVAILABLE:
        try:
            logger.info("Fetching %s from Yahoo Finance (%s → %s)", ticker, start, end)
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

            if df.empty:
                raise ValueError(f"Empty response for {ticker}")

            # Flatten multi-level columns if present (yfinance ≥0.2.x)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.dropna(how="all", inplace=True)

            if save:
                df.to_csv(csv_path)
                logger.info("Saved raw data → %s", csv_path)

            logger.info("Fetched %d rows for %s", len(df), ticker)
            return df

        except Exception as exc:
            logger.warning("yfinance failed for %s: %s — trying CSV fallback", ticker, exc)

    # ── CSV Fallback ──────────────────────────────────────────
    if csv_path.exists():
        logger.info("Loading cached CSV for %s from %s", ticker, csv_path)
        df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
        return df

    # ── Synthetic Data Generator (last resort) ────────────────
    logger.warning("No data source available for %s — generating synthetic data", ticker)
    df = _generate_synthetic_data(ticker, start, end)
    if save:
        df.to_csv(csv_path)
        logger.info("Saved synthetic data → %s", csv_path)
    return df


# ─────────────────────────────────────────────────────────────
# 2. Batch Fetch for Multiple Tickers
# ─────────────────────────────────────────────────────────────
def fetch_multiple_stocks(
    tickers: list = None,
    start: str = None,
    end: str = None,
) -> dict:
    """
    Fetch data for a list of tickers, returning a dict of DataFrames.

    Returns
    -------
    { 'AAPL': df_aapl, 'MSFT': df_msft, ... }
    """
    tickers = tickers or cfg["stocks"]["default_tickers"]
    result = {}
    for ticker in tickers:
        try:
            df = fetch_stock_data(ticker, start=start, end=end)
            result[ticker] = df
            time.sleep(0.5)          # polite delay — avoids Yahoo rate limits
        except Exception as exc:
            logger.error("Failed to fetch %s: %s", ticker, exc)
    logger.info("Fetched %d / %d tickers successfully", len(result), len(tickers))
    return result


# ─────────────────────────────────────────────────────────────
# 3. Sample Headlines for Sentiment Module
# ─────────────────────────────────────────────────────────────
def create_sample_headlines(path: str = None) -> None:
    """
    Writes a JSON file of sample financial news headlines.
    Used by the sentiment analysis module when live APIs are unavailable.
    """
    path = path or str(PROJECT_ROOT / "data" / "sample_headlines.json")
    headlines = [
        {"date": "2024-01-15", "ticker": "AAPL", "headline": "Apple reports record quarterly revenue, beats expectations"},
        {"date": "2024-01-16", "ticker": "AAPL", "headline": "iPhone sales disappoint in China amid strong competition"},
        {"date": "2024-01-17", "ticker": "MSFT", "headline": "Microsoft Azure cloud revenue surges 30% year over year"},
        {"date": "2024-01-18", "ticker": "MSFT", "headline": "Microsoft faces EU antitrust scrutiny over Teams bundling"},
        {"date": "2024-01-19", "ticker": "GOOGL", "headline": "Google AI investments drive optimism among analysts"},
        {"date": "2024-01-22", "ticker": "GOOGL", "headline": "Alphabet misses ad revenue estimates amid slow ad market"},
        {"date": "2024-01-23", "ticker": "TSLA", "headline": "Tesla deliveries hit new record, stock surges"},
        {"date": "2024-01-24", "ticker": "TSLA", "headline": "Tesla price cuts pressure margins, investors worried"},
        {"date": "2024-01-25", "ticker": "AMZN", "headline": "Amazon AWS growth reaccelerates, beats street estimates"},
        {"date": "2024-01-26", "ticker": "AMZN", "headline": "Amazon logistics costs rise as holiday returns mount"},
        {"date": "2024-02-01", "ticker": "AAPL", "headline": "Apple Vision Pro launch draws mixed consumer reviews"},
        {"date": "2024-02-02", "ticker": "MSFT", "headline": "Microsoft Copilot AI adoption growing rapidly across enterprise"},
        {"date": "2024-02-05", "ticker": "TSLA", "headline": "Tesla expands Supercharger network to Europe"},
        {"date": "2024-02-06", "ticker": "GOOGL", "headline": "Google layoffs signal cost discipline, market applauds"},
        {"date": "2024-02-07", "ticker": "AMZN", "headline": "Amazon Prime Video to add ads starting this month"},
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(headlines, f, indent=2)
    logger.info("Sample headlines written → %s", path)


# ─────────────────────────────────────────────────────────────
# 4. Synthetic Data Generator (offline fallback)
# ─────────────────────────────────────────────────────────────
def _generate_synthetic_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Generates realistic-looking OHLCV data using Geometric Brownian Motion —
    the same mathematical model used in the Black-Scholes options pricing formula.

    This is NOT real stock data. It is used ONLY when no data source is available.
    """
    logger.info("Generating synthetic GBM data for %s", ticker)

    # Seed based on ticker so the same ticker always produces the same data
    seed = sum(ord(c) for c in ticker)
    rng  = np.random.default_rng(seed)

    dates = pd.bdate_range(start=start, end=end)   # business days only
    n     = len(dates)

    # GBM parameters (loosely calibrated to large-cap US equities)
    mu    = 0.0003    # daily drift (~7.5% annual)
    sigma = 0.018     # daily volatility (~28% annual)
    S0    = rng.uniform(80, 400)   # random starting price

    # Simulate log-normal daily returns
    returns = rng.normal(mu, sigma, n)
    prices  = S0 * np.exp(np.cumsum(returns))

    # Build OHLCV from close prices
    high    = prices * (1 + rng.uniform(0.002, 0.015, n))
    low     = prices * (1 - rng.uniform(0.002, 0.015, n))
    open_   = low + rng.uniform(0, 1, n) * (high - low)
    volume  = rng.integers(5_000_000, 80_000_000, n)

    df = pd.DataFrame({
        "Open":   open_,
        "High":   high,
        "Low":    low,
        "Close":  prices,
        "Volume": volume,
    }, index=dates)
    df.index.name = "Date"
    return df


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ensure_directories()
    create_sample_headlines()

    # Fetch single ticker
    df = fetch_stock_data("AAPL", start="2023-01-01", end="2024-01-01")
    print(df.tail())
    print(f"\nShape: {df.shape}  |  Date range: {df.index[0].date()} → {df.index[-1].date()}")

    # Fetch multiple
    stocks = fetch_multiple_stocks(["AAPL", "MSFT"], start="2023-01-01", end="2024-01-01")
    for t, d in stocks.items():
        print(f"{t}: {len(d)} rows")

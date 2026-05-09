# ============================================================
# src/etl_pipeline.py — Local ETL Pipeline with SQLite
# Stock Market Data Analyzer
# ============================================================
"""
ETL = Extract → Transform → Load

Extract  : Pull raw OHLCV data from Yahoo Finance (or CSV fallback)
Transform: Clean data + engineer features (returns, MAs, volatility)
Load     : Persist processed data to local SQLite database

WHY ETL IN A STUDENT PROJECT?
  Real fintech systems ingest market data through ETL pipelines
  (Bloomberg, Refinitiv, Snowflake, etc.).  This local SQLite version
  replicates the same pattern at zero cost — demonstrating that you
  understand production data engineering, not just scripting.
"""

import sqlite3
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

from utils import get_logger, load_config, ensure_directories, PROJECT_ROOT
from data_fetcher import fetch_stock_data, fetch_multiple_stocks
from data_cleaner  import clean_stock_data

logger = get_logger("etl_pipeline")
cfg    = load_config()

DB_PATH = PROJECT_ROOT / cfg["etl"]["database_path"]


# ─────────────────────────────────────────────────────────────
# 1. Database Setup
# ─────────────────────────────────────────────────────────────
def init_database() -> sqlite3.Connection:
    """
    Create (or connect to) the local SQLite database and
    ensure all required tables exist.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))

    conn.execute("""
        CREATE TABLE IF NOT EXISTS stock_prices (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker      TEXT    NOT NULL,
            date        TEXT    NOT NULL,
            open        REAL,
            high        REAL,
            low         REAL,
            close       REAL,
            volume      INTEGER,
            is_outlier  INTEGER DEFAULT 0,
            ingested_at TEXT,
            UNIQUE(ticker, date)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS etl_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      TEXT,
            ticker      TEXT,
            rows_loaded INTEGER,
            status      TEXT,
            timestamp   TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS features (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker          TEXT    NOT NULL,
            date            TEXT    NOT NULL,
            daily_return    REAL,
            log_return      REAL,
            ma20            REAL,
            ma50            REAL,
            ma200           REAL,
            volatility_21   REAL,
            rsi14           REAL,
            bb_upper        REAL,
            bb_lower        REAL,
            UNIQUE(ticker, date)
        )
    """)

    conn.commit()
    logger.info("Database initialised at %s", DB_PATH)
    return conn


# ─────────────────────────────────────────────────────────────
# 2. Load (Write) Stage
# ─────────────────────────────────────────────────────────────
def load_prices_to_db(conn: sqlite3.Connection, df: pd.DataFrame, ticker: str) -> int:
    """
    Inserts or replaces OHLCV rows for a ticker into stock_prices table.
    Returns number of rows inserted.
    """
    now = datetime.utcnow().isoformat()
    records = []
    for date, row in df.iterrows():
        records.append((
            ticker,
            str(date.date()),
            float(row.get("Open",  0) or 0),
            float(row.get("High",  0) or 0),
            float(row.get("Low",   0) or 0),
            float(row.get("Close", 0) or 0),
            int(  row.get("Volume", 0) or 0),
            int(  row.get("IsOutlier", False)),
            now,
        ))

    conn.executemany("""
        INSERT OR REPLACE INTO stock_prices
            (ticker, date, open, high, low, close, volume, is_outlier, ingested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, records)
    conn.commit()
    logger.info("Loaded %d rows for %s into stock_prices", len(records), ticker)
    return len(records)


def load_features_to_db(conn: sqlite3.Connection, feat_df: pd.DataFrame, ticker: str) -> None:
    """Inserts or replaces engineered feature rows."""
    feat_df = feat_df.copy().reset_index()
    feat_df.rename(columns={"Date": "date"}, inplace=True)
    feat_df["ticker"] = ticker
    feat_df["date"] = feat_df["date"].astype(str)

    col_map = {
        "DailyReturn":  "daily_return",
        "LogReturn":    "log_return",
        "MA20":         "ma20",
        "MA50":         "ma50",
        "MA200":        "ma200",
        "Volatility21": "volatility_21",
        "RSI14":        "rsi14",
        "BB_Upper":     "bb_upper",
        "BB_Lower":     "bb_lower",
    }
    feat_df.rename(columns=col_map, inplace=True)

    columns = ["ticker", "date", "daily_return", "log_return",
               "ma20", "ma50", "ma200", "volatility_21", "rsi14",
               "bb_upper", "bb_lower"]
    existing = [c for c in columns if c in feat_df.columns]
    feat_df = feat_df[existing]

    for _, row in feat_df.iterrows():
        placeholders = ", ".join(["?"] * len(existing))
        cols_str     = ", ".join(existing)
        conn.execute(
            f"INSERT OR REPLACE INTO features ({cols_str}) VALUES ({placeholders})",
            tuple(row),
        )
    conn.commit()


# ─────────────────────────────────────────────────────────────
# 3. Extract (Read) from DB
# ─────────────────────────────────────────────────────────────
def read_prices_from_db(conn: sqlite3.Connection, ticker: str) -> pd.DataFrame:
    """Query processed prices from SQLite and return a DataFrame."""
    query = """
        SELECT date, open, high, low, close, volume, is_outlier
        FROM stock_prices
        WHERE ticker = ?
        ORDER BY date ASC
    """
    df = pd.read_sql_query(query, conn, params=(ticker,))
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    df.index.name = "Date"
    df.columns = [c.title() for c in df.columns]
    return df


def read_features_from_db(conn: sqlite3.Connection, ticker: str) -> pd.DataFrame:
    """Query features from SQLite."""
    query = """
        SELECT * FROM features WHERE ticker = ? ORDER BY date ASC
    """
    df = pd.read_sql_query(query, conn, params=(ticker,))
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return df


# ─────────────────────────────────────────────────────────────
# 4. Feature Engineering (Transform Stage)
# ─────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates all features from clean OHLCV data.
    These features power the dashboard, visualisations, and ML model.
    """
    feat = df[["Close"]].copy()
    close = df["Close"]

    # --- Returns ---
    feat["DailyReturn"] = close.pct_change()
    feat["LogReturn"]   = np.log(close / close.shift(1))

    # --- Moving Averages ---
    feat["MA20"]  = close.rolling(20).mean()
    feat["MA50"]  = close.rolling(50).mean()
    feat["MA200"] = close.rolling(200).mean()

    # --- Rolling Volatility (annualised) ---
    feat["Volatility21"] = feat["LogReturn"].rolling(21).std() * np.sqrt(252)

    # --- RSI (14-day) ---
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    feat["RSI14"] = 100 - (100 / (1 + rs))

    # --- Bollinger Bands (20-day, 2 std) ---
    roll_std       = close.rolling(20).std()
    feat["BB_Upper"] = feat["MA20"] + 2 * roll_std
    feat["BB_Lower"] = feat["MA20"] - 2 * roll_std

    feat.dropna(how="all", inplace=True)
    return feat


# ─────────────────────────────────────────────────────────────
# 5. Full Pipeline Runner
# ─────────────────────────────────────────────────────────────
def run_pipeline(
    tickers: list = None,
    start: str = None,
    end: str = None,
) -> dict:
    """
    Orchestrates the full ETL pipeline:
      Extract  → fetch raw data
      Transform→ clean + engineer features
      Load     → write to SQLite
    Returns a dict of {ticker: (clean_df, features_df)}
    """
    ensure_directories()
    tickers = tickers or cfg["stocks"]["default_tickers"]
    start   = start   or cfg["stocks"]["default_start"]
    end     = end     or cfg["stocks"]["default_end"]

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    conn   = init_database()
    results = {}

    logger.info("═" * 55)
    logger.info("ETL PIPELINE RUN — %s", run_id)
    logger.info("Tickers : %s", tickers)
    logger.info("Window  : %s → %s", start, end)
    logger.info("═" * 55)

    for ticker in tickers:
        try:
            # EXTRACT
            raw_df = fetch_stock_data(ticker, start=start, end=end)

            # TRANSFORM
            clean_df = clean_stock_data(raw_df, ticker)
            feat_df  = engineer_features(clean_df)

            # LOAD
            rows = load_prices_to_db(conn, clean_df, ticker)
            load_features_to_db(conn, feat_df, ticker)

            # Log success
            conn.execute("""
                INSERT INTO etl_log (run_id, ticker, rows_loaded, status, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (run_id, ticker, rows, "SUCCESS", datetime.utcnow().isoformat()))
            conn.commit()

            results[ticker] = {"prices": clean_df, "features": feat_df}
            logger.info("[%s] ✓ Pipeline complete — %d price rows, %d feature rows",
                        ticker, len(clean_df), len(feat_df))

        except Exception as exc:
            conn.execute("""
                INSERT INTO etl_log (run_id, ticker, rows_loaded, status, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (run_id, ticker, 0, f"FAILED: {exc}", datetime.utcnow().isoformat()))
            conn.commit()
            logger.error("[%s] ✗ Pipeline FAILED: %s", ticker, exc)

    conn.close()
    logger.info("Pipeline run complete. %d / %d tickers succeeded.", len(results), len(tickers))
    return results


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = run_pipeline(
        tickers=["AAPL", "MSFT"],
        start="2023-01-01",
        end="2024-01-01",
    )
    for ticker, data in results.items():
        print(f"\n{'─'*50}")
        print(f"  {ticker}  —  {len(data['prices'])} price rows  |  {len(data['features'])} feature rows")
        print(data["features"].tail(3).to_string())

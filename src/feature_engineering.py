# ============================================================
# src/feature_engineering.py — Financial Feature Engineering
# Stock Market Data Analyzer
# ============================================================
"""
Standalone feature engineering module.
Re-exports engineer_features() from etl_pipeline for convenience,
and adds extra indicators used by the LSTM and backtesting modules.
"""

import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
from utils import get_logger

logger = get_logger("feature_engineering")


def compute_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a clean OHLCV DataFrame and returns a wide DataFrame
    with all technical indicators appended as columns.
    """
    close  = df["Close"]
    high   = df["High"]
    low    = df["Low"]
    volume = df["Volume"]

    out = df.copy()

    # ── Returns ──────────────────────────────────────────────
    out["DailyReturn"]   = close.pct_change()
    out["LogReturn"]     = np.log(close / close.shift(1))
    out["CumReturn"]     = (1 + out["DailyReturn"]).cumprod() - 1

    # ── Moving Averages ───────────────────────────────────────
    for w in [5, 10, 20, 50, 200]:
        out[f"MA{w}"] = close.rolling(w).mean()

    # ── Exponential Moving Averages ───────────────────────────
    for w in [12, 26]:
        out[f"EMA{w}"] = close.ewm(span=w, adjust=False).mean()

    # ── MACD ──────────────────────────────────────────────────
    out["MACD"]        = out["EMA12"] - out["EMA26"]
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"]   = out["MACD"] - out["MACD_Signal"]

    # ── Bollinger Bands ───────────────────────────────────────
    roll20_std       = close.rolling(20).std()
    out["BB_Upper"]  = out["MA20"] + 2 * roll20_std
    out["BB_Lower"]  = out["MA20"] - 2 * roll20_std
    out["BB_Width"]  = out["BB_Upper"] - out["BB_Lower"]

    # ── RSI ───────────────────────────────────────────────────
    delta    = close.diff()
    gain     = delta.clip(lower=0).rolling(14).mean()
    loss     = (-delta.clip(upper=0)).rolling(14).mean()
    out["RSI14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # ── ATR (Average True Range) — measures volatility ────────
    tr1           = high - low
    tr2           = (high - close.shift(1)).abs()
    tr3           = (low  - close.shift(1)).abs()
    true_range    = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    out["ATR14"]  = true_range.rolling(14).mean()

    # ── Volume SMA ────────────────────────────────────────────
    out["VolMA20"] = volume.rolling(20).mean()
    out["VolRatio"]= volume / (out["VolMA20"] + 1e-9)   # rel. volume

    # ── Rolling Volatility ────────────────────────────────────
    out["Vol21"]   = out["LogReturn"].rolling(21).std() * np.sqrt(252)

    # ── Momentum ──────────────────────────────────────────────
    out["Mom20"]   = close - close.shift(20)   # 20-day price momentum

    return out

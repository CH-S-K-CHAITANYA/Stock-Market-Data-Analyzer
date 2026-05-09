# ============================================================
# src/risk_monitor.py — Risk Monitoring & Alert System
# Stock Market Data Analyzer
# ============================================================
"""
Simulates a real-time risk monitoring system:
  - Checks for unusual volatility spikes
  - Detects when VaR thresholds are breached
  - Raises RSI overbought/oversold alerts
  - Monitors drawdown magnitude
  - Generates a risk alert summary table

In real fintech, systems like this run every second on live feeds.
Here we simulate it on historical data to demonstrate the pattern.
"""

import warnings
import pandas as pd
import numpy as np
from datetime import datetime

warnings.filterwarnings("ignore")
from utils import get_logger, load_config
from volatility_analysis import rolling_volatility, value_at_risk, full_risk_summary

logger = get_logger("risk_monitor")
cfg    = load_config()


# ─────────────────────────────────────────────────────────────
# Risk Thresholds
# ─────────────────────────────────────────────────────────────
THRESHOLDS = {
    "vol_spike_pct":      0.50,   # annualised vol > 50% → HIGH RISK
    "vol_moderate_pct":   0.30,   # annualised vol > 30% → MODERATE RISK
    "drawdown_severe":   -0.20,   # drawdown < -20%      → SEVERE
    "drawdown_moderate": -0.10,   # drawdown < -10%      → MODERATE
    "rsi_overbought":     70,
    "rsi_oversold":       30,
    "var_high":           0.04,   # daily VaR > 4%       → HIGH RISK
}


# ─────────────────────────────────────────────────────────────
# 1. Volatility Alert
# ─────────────────────────────────────────────────────────────
def check_volatility_alert(df: pd.DataFrame, ticker: str = "STOCK") -> dict:
    """Checks the most recent 21-day rolling volatility and raises alert."""
    vol_series = rolling_volatility(df, window=21)
    current_vol = vol_series.dropna().iloc[-1]

    if current_vol > THRESHOLDS["vol_spike_pct"]:
        level, msg = "HIGH", f"Annualised vol = {current_vol:.1%} (>50%) — extreme risk"
    elif current_vol > THRESHOLDS["vol_moderate_pct"]:
        level, msg = "MODERATE", f"Annualised vol = {current_vol:.1%} (>30%) — elevated risk"
    else:
        level, msg = "LOW", f"Annualised vol = {current_vol:.1%} — within normal range"

    return {"ticker": ticker, "metric": "Volatility", "level": level,
            "value": round(current_vol, 4), "message": msg}


# ─────────────────────────────────────────────────────────────
# 2. VaR Alert
# ─────────────────────────────────────────────────────────────
def check_var_alert(df: pd.DataFrame, ticker: str = "STOCK") -> dict:
    """Checks current VaR against threshold."""
    returns = df["Close"].pct_change().dropna()
    var_val = value_at_risk(returns, confidence=0.95, method="historical")

    if var_val > THRESHOLDS["var_high"]:
        level = "HIGH"
        msg = f"1-day 95% VaR = {var_val:.2%} — above 4% risk threshold"
    else:
        level = "NORMAL"
        msg = f"1-day 95% VaR = {var_val:.2%} — within acceptable range"

    return {"ticker": ticker, "metric": "VaR (95%)", "level": level,
            "value": round(var_val, 4), "message": msg}


# ─────────────────────────────────────────────────────────────
# 3. Drawdown Alert
# ─────────────────────────────────────────────────────────────
def check_drawdown_alert(df: pd.DataFrame, ticker: str = "STOCK") -> dict:
    """Checks current drawdown from recent peak."""
    prices   = df["Close"]
    peak     = prices.cummax()
    drawdown = ((prices - peak) / peak).iloc[-1]

    if drawdown < THRESHOLDS["drawdown_severe"]:
        level = "SEVERE"
        msg = f"Current drawdown = {drawdown:.1%} (>20% below peak) — severe drawdown"
    elif drawdown < THRESHOLDS["drawdown_moderate"]:
        level = "MODERATE"
        msg = f"Current drawdown = {drawdown:.1%} (>10% below peak) — notable pullback"
    else:
        level = "NORMAL"
        msg = f"Current drawdown = {drawdown:.1%} — near peak levels"

    return {"ticker": ticker, "metric": "Drawdown", "level": level,
            "value": round(float(drawdown), 4), "message": msg}


# ─────────────────────────────────────────────────────────────
# 4. RSI Alert
# ─────────────────────────────────────────────────────────────
def check_rsi_alert(df: pd.DataFrame, ticker: str = "STOCK") -> dict:
    """Checks RSI for overbought/oversold conditions."""
    if "RSI14" not in df.columns:
        delta = df["Close"].diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rsi   = 100 - (100 / (1 + gain / (loss + 1e-9)))
    else:
        rsi = df["RSI14"]

    current_rsi = rsi.dropna().iloc[-1]

    if current_rsi > THRESHOLDS["rsi_overbought"]:
        level = "OVERBOUGHT"
        msg = f"RSI = {current_rsi:.1f} — overbought territory (>70), potential pullback"
    elif current_rsi < THRESHOLDS["rsi_oversold"]:
        level = "OVERSOLD"
        msg = f"RSI = {current_rsi:.1f} — oversold territory (<30), potential bounce"
    else:
        level = "NEUTRAL"
        msg = f"RSI = {current_rsi:.1f} — neutral momentum zone"

    return {"ticker": ticker, "metric": "RSI (14)", "level": level,
            "value": round(float(current_rsi), 2), "message": msg}


# ─────────────────────────────────────────────────────────────
# 5. Full Risk Report
# ─────────────────────────────────────────────────────────────
def generate_risk_report(stocks: dict, benchmark_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Runs all risk checks for multiple tickers and returns
    a clean risk report DataFrame.
    """
    all_alerts = []
    summary_rows = []

    for ticker, df in stocks.items():
        alerts = [
            check_volatility_alert(df, ticker),
            check_var_alert(df, ticker),
            check_drawdown_alert(df, ticker),
            check_rsi_alert(df, ticker),
        ]
        all_alerts.extend(alerts)

        risk_summary = full_risk_summary(df, ticker, benchmark_df)
        summary_rows.append(risk_summary)

    alert_df   = pd.DataFrame(all_alerts)
    summary_df = pd.DataFrame(summary_rows)

    logger.info("Risk report generated for %d tickers", len(stocks))
    return alert_df, summary_df


# ─────────────────────────────────────────────────────────────
# 6. Simulated Real-Time Monitor (one tick)
# ─────────────────────────────────────────────────────────────
def simulate_realtime_tick(df: pd.DataFrame, ticker: str = "STOCK") -> dict:
    """
    Simulates what a real-time risk monitor would display for a
    single market data tick (latest bar).

    In production: this function is called every few seconds
    as new price data streams in.  Here we use the last row.
    """
    last = df.dropna().iloc[-1]
    prev = df.dropna().iloc[-2]

    change     = (last["Close"] - prev["Close"]) / prev["Close"]
    returns    = df["Close"].pct_change().dropna()
    today_rank = (returns < change).sum() / len(returns)   # percentile

    return {
        "timestamp":        datetime.now().strftime("%H:%M:%S"),
        "ticker":           ticker,
        "last_close":       round(float(last["Close"]), 2),
        "daily_change_pct": round(float(change) * 100, 2),
        "return_percentile": round(today_rank * 100, 1),
        "52w_high":         round(float(df["High"].rolling(252).max().iloc[-1]), 2),
        "52w_low":          round(float(df["Low"].rolling(252).min().iloc[-1]), 2),
        "vol_alert":        check_volatility_alert(df, ticker)["level"],
        "var_alert":        check_var_alert(df, ticker)["level"],
        "drawdown_alert":   check_drawdown_alert(df, ticker)["level"],
        "rsi_signal":       check_rsi_alert(df, ticker)["level"],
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

    stocks = {
        t: clean_stock_data(fetch_stock_data(t, "2022-01-01", "2024-01-01"), t)
        for t in ["AAPL", "TSLA"]
    }

    alerts, summary = generate_risk_report(stocks)
    print("\n── RISK ALERTS ─────────────────────────────────")
    print(alerts.to_string(index=False))
    print("\n── RISK SUMMARY ────────────────────────────────")
    print(summary[["ticker", "annualised_return_pct", "annualised_volatility_pct",
                    "var_95_daily_pct", "sharpe_ratio", "max_drawdown_pct"]].to_string(index=False))

    print("\n── REALTIME TICK SIM ───────────────────────────")
    print(json.dumps(simulate_realtime_tick(stocks["AAPL"], "AAPL"), indent=2))

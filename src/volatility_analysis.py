# ============================================================
# src/volatility_analysis.py — Volatility & Risk Metrics
# Stock Market Data Analyzer
# ============================================================
"""
Calculates:
  - Rolling historical volatility (annualised)
  - Value at Risk (VaR) — parametric and historical methods
  - Sharpe Ratio
  - Maximum Drawdown
  - Beta (relative to a benchmark)
  - Sortino Ratio

WHAT IS VOLATILITY?
  In finance, volatility = standard deviation of returns.
  Higher volatility = higher risk = wider price swings.
  A stock with 30% annualised volatility moves ~30% up or down
  in a typical year.

WHAT IS VALUE AT RISK (VaR)?
  VaR at 95% confidence = the maximum daily loss you could expect
  on 95% of trading days.
  e.g. "My portfolio has a 1-day 95% VaR of $2,000" means:
  on 95% of days, losses will be below $2,000.
"""

import warnings
import pandas as pd
import numpy as np
from scipy import stats

warnings.filterwarnings("ignore")
from utils import get_logger, load_config

logger = get_logger("volatility_analysis")
cfg    = load_config()


# ─────────────────────────────────────────────────────────────
# 1. Rolling Volatility
# ─────────────────────────────────────────────────────────────
def rolling_volatility(df: pd.DataFrame, window: int = 21) -> pd.Series:
    """
    Annualised rolling historical volatility using log returns.
    window = number of trading days (21 ≈ 1 month, 63 ≈ 1 quarter)
    Multiply daily std by sqrt(252) to annualise.
    """
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    vol = log_ret.rolling(window).std() * np.sqrt(252)
    vol.name = f"Vol{window}"
    return vol


# ─────────────────────────────────────────────────────────────
# 2. Value at Risk
# ─────────────────────────────────────────────────────────────
def value_at_risk(
    returns: pd.Series,
    confidence: float = 0.95,
    holding_days: int = 1,
    method: str = "historical",
) -> float:
    """
    Compute 1-day Value at Risk.

    method = 'historical'  — use the empirical distribution (non-parametric)
    method = 'parametric'  — assume normal distribution

    Returns a positive number representing the loss amount
    (e.g. 0.023 = 2.3% daily loss at given confidence).
    """
    returns = returns.dropna()

    if method == "historical":
        var = -np.percentile(returns, (1 - confidence) * 100)
    elif method == "parametric":
        mu, sigma = returns.mean(), returns.std()
        var = -(mu + stats.norm.ppf(1 - confidence) * sigma)
    else:
        raise ValueError(f"Unknown VaR method: {method}")

    # Scaled for multi-day holding period
    var_scaled = var * np.sqrt(holding_days)
    return float(round(var_scaled, 6))


def conditional_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    CVaR (Expected Shortfall) = average loss BEYOND the VaR threshold.
    A more conservative risk measure than VaR.
    """
    returns = returns.dropna()
    var_threshold = np.percentile(returns, (1 - confidence) * 100)
    cvar = -returns[returns <= var_threshold].mean()
    return float(round(cvar, 6))


# ─────────────────────────────────────────────────────────────
# 3. Sharpe Ratio
# ─────────────────────────────────────────────────────────────
def sharpe_ratio(returns: pd.Series, risk_free_rate: float = None) -> float:
    """
    Sharpe = (Return - RiskFree) / Volatility
    Annualised.  Higher is better.  >1.0 = acceptable, >2.0 = excellent.
    """
    if risk_free_rate is None:
        risk_free_rate = cfg["risk"]["risk_free_rate"]

    daily_rf = risk_free_rate / 252
    excess   = returns.dropna() - daily_rf
    if excess.std() == 0:
        return 0.0
    sharpe = (excess.mean() / excess.std()) * np.sqrt(252)
    return float(round(sharpe, 4))


# ─────────────────────────────────────────────────────────────
# 4. Sortino Ratio (penalises only downside risk)
# ─────────────────────────────────────────────────────────────
def sortino_ratio(returns: pd.Series, risk_free_rate: float = None) -> float:
    """
    Like Sharpe but divides by downside deviation only.
    Better metric when return distributions are not symmetric.
    """
    if risk_free_rate is None:
        risk_free_rate = cfg["risk"]["risk_free_rate"]

    daily_rf   = risk_free_rate / 252
    excess     = returns.dropna() - daily_rf
    downside   = excess[excess < 0].std()
    if downside == 0:
        return 0.0
    sortino = (excess.mean() / downside) * np.sqrt(252)
    return float(round(sortino, 4))


# ─────────────────────────────────────────────────────────────
# 5. Maximum Drawdown
# ─────────────────────────────────────────────────────────────
def max_drawdown(prices: pd.Series) -> dict:
    """
    Maximum Drawdown = largest peak-to-trough decline.
    Tells you the worst loss an investor would have suffered
    if they bought at the peak and sold at the trough.
    """
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax
    mdd = drawdown.min()
    mdd_date = drawdown.idxmin()
    peak_date = prices[:mdd_date].idxmax()

    return {
        "max_drawdown_pct":  round(float(mdd) * 100, 2),
        "peak_date":         str(peak_date.date()),
        "trough_date":       str(mdd_date.date()),
        "drawdown_duration_days": (mdd_date - peak_date).days,
    }


# ─────────────────────────────────────────────────────────────
# 6. Beta (market sensitivity)
# ─────────────────────────────────────────────────────────────
def compute_beta(stock_returns: pd.Series, market_returns: pd.Series) -> float:
    """
    Beta measures how much a stock moves relative to the market.
    Beta = 1.0  → moves exactly with the market
    Beta > 1.0  → more volatile than market (aggressive)
    Beta < 1.0  → less volatile than market (defensive)
    """
    aligned = pd.concat([stock_returns, market_returns], axis=1).dropna()
    if len(aligned) < 10:
        return 1.0
    cov    = aligned.cov().iloc[0, 1]
    var    = aligned.iloc[:, 1].var()
    beta   = cov / (var + 1e-9)
    return float(round(beta, 4))


# ─────────────────────────────────────────────────────────────
# 7. Full Risk Summary
# ─────────────────────────────────────────────────────────────
def full_risk_summary(df: pd.DataFrame, ticker: str = "STOCK",
                      benchmark_df: pd.DataFrame = None) -> dict:
    """
    Returns a comprehensive risk summary dict for a single stock.
    """
    returns = df["Close"].pct_change().dropna()

    summary = {
        "ticker":                 ticker,
        "period_start":           str(df.index.min().date()),
        "period_end":             str(df.index.max().date()),
        "trading_days":           len(df),
        "avg_daily_return_pct":   round(float(returns.mean()) * 100, 4),
        "annualised_return_pct":  round(float(returns.mean() * 252) * 100, 2),
        "annualised_volatility_pct": round(float(returns.std() * np.sqrt(252)) * 100, 2),
        "var_95_daily_pct":       round(value_at_risk(returns, 0.95) * 100, 2),
        "cvar_95_daily_pct":      round(conditional_var(returns, 0.95) * 100, 2),
        "sharpe_ratio":           sharpe_ratio(returns),
        "sortino_ratio":          sortino_ratio(returns),
        **max_drawdown(df["Close"]),
    }

    if benchmark_df is not None and "Close" in benchmark_df.columns:
        bench_ret = benchmark_df["Close"].pct_change().dropna()
        summary["beta"] = compute_beta(returns, bench_ret)
    else:
        summary["beta"] = "N/A (no benchmark)"

    return summary


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, json
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))

    from data_fetcher import fetch_stock_data
    from data_cleaner  import clean_stock_data

    df    = clean_stock_data(fetch_stock_data("AAPL", "2022-01-01", "2024-01-01"), "AAPL")
    bench = clean_stock_data(fetch_stock_data("SPY",  "2022-01-01", "2024-01-01"), "SPY")

    print(json.dumps(full_risk_summary(df, "AAPL", bench), indent=2))

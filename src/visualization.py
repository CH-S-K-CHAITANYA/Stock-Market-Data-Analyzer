# ============================================================
# src/visualization.py — All Charts & Visualisations
# Stock Market Data Analyzer
# ============================================================
"""
Generates publication-quality financial charts using Matplotlib.

Design philosophy:
  - Clean fintech dashboard aesthetics
  - Professional typography and spacing
  - Muted colour palette (dark blue, slate, amber, soft red/green)
  - Minimal grid lines, no chartjunk
  - Every chart saved to outputs/ for GitHub upload
"""

import warnings
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import seaborn as sns
    SNS_AVAILABLE = True
except ImportError:
    SNS_AVAILABLE = False

from utils import get_logger, PROJECT_ROOT

logger = get_logger("visualization")
OUTPUTS = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────
C = {
    "blue":    "#1A3A5C",
    "blue2":   "#2C6FAC",
    "teal":    "#2E9B8F",
    "amber":   "#E8A838",
    "red":     "#C0392B",
    "green":   "#1E8449",
    "slate":   "#546E7A",
    "light":   "#F4F6F8",
    "border":  "#CBD5E0",
    "text":    "#1C2833",
    "subtext": "#5D6D7E",
    "grid":    "#ECF0F1",
}

# ── Global style ───────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":   C["light"],
    "axes.facecolor":     "white",
    "axes.edgecolor":     C["border"],
    "axes.labelcolor":    C["text"],
    "axes.titleweight":   "bold",
    "axes.titlepad":      12,
    "axes.titlesize":     13,
    "axes.labelsize":     10,
    "xtick.color":        C["subtext"],
    "ytick.color":        C["subtext"],
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "grid.color":         C["grid"],
    "grid.linewidth":     0.6,
    "legend.fontsize":    9,
    "legend.framealpha":  0.8,
    "font.family":        "DejaVu Sans",
    "figure.dpi":         120,
})


def _save(fig: plt.Figure, filename: str) -> str:
    """Save figure to outputs/ directory and close."""
    path = str(OUTPUTS / filename)
    fig.savefig(path, bbox_inches="tight", facecolor=C["light"])
    plt.close(fig)
    logger.info("Chart saved → %s", path)
    return path


def _add_watermark(ax, text="Educational Only — Not Financial Advice"):
    ax.text(0.5, 0.01, text, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7,
            color=C["subtext"], alpha=0.5, style="italic")


# ─────────────────────────────────────────────────────────────
# 1. Closing Price + Volume
# ─────────────────────────────────────────────────────────────
def plot_price_history(df: pd.DataFrame, ticker: str = "STOCK") -> str:
    """Line chart of closing price with volume bar chart below."""
    fig = plt.figure(figsize=(14, 7))
    gs  = GridSpec(3, 1, hspace=0.04, height_ratios=[3, 1, 0])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    # Price line
    ax1.plot(df.index, df["Close"], color=C["blue"], linewidth=1.4, label="Close")
    ax1.fill_between(df.index, df["Close"], df["Close"].min(),
                     alpha=0.05, color=C["blue"])
    ax1.set_title(f"{ticker}  —  Historical Closing Price", fontweight="bold")
    ax1.set_ylabel("Price (USD)")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.2f}"))
    ax1.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax1.legend()
    _add_watermark(ax1)

    # Volume bars
    vol_colors = [C["green"] if r >= 0 else C["red"]
                  for r in df["Close"].pct_change().fillna(0)]
    ax2.bar(df.index, df["Volume"], color=vol_colors, alpha=0.7, width=1)
    ax2.set_ylabel("Volume", fontsize=8)
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M"))
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax2.tick_params(labelbottom=False)

    plt.setp(ax1.get_xticklabels(), visible=False)
    fig.patch.set_facecolor(C["light"])
    return _save(fig, f"{ticker}_price_history.png")


# ─────────────────────────────────────────────────────────────
# 2. Moving Averages
# ─────────────────────────────────────────────────────────────
def plot_moving_averages(df: pd.DataFrame, ticker: str = "STOCK",
                         windows: list = [20, 50, 200]) -> str:
    """Price with multiple moving averages overlaid."""
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(df.index, df["Close"], color=C["slate"], linewidth=1, alpha=0.8,
            label="Close Price", zorder=1)

    ma_colors = [C["amber"], C["teal"], C["red"]]
    for w, col in zip(windows, ma_colors):
        col_name = f"SMA{w}" if f"SMA{w}" in df.columns else None
        if col_name is None:
            series = df["Close"].rolling(w).mean()
        else:
            series = df[col_name]
        ax.plot(df.index, series, color=col, linewidth=1.4,
                label=f"{w}-day MA", linestyle="--")

    # Add BUY/SELL signals if present
    if "Signal" in df.columns:
        buys  = df[df["Signal"] ==  1]
        sells = df[df["Signal"] == -1]
        ax.scatter(buys.index,  buys["Close"],  marker="^", color=C["green"],
                   s=80, zorder=5, label="BUY Signal")
        ax.scatter(sells.index, sells["Close"], marker="v", color=C["red"],
                   s=80, zorder=5, label="SELL Signal")

    ax.set_title(f"{ticker}  —  Moving Average Analysis", fontweight="bold")
    ax.set_ylabel("Price (USD)")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.2f}"))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")
    _add_watermark(ax)
    fig.patch.set_facecolor(C["light"])
    return _save(fig, f"{ticker}_moving_averages.png")


# ─────────────────────────────────────────────────────────────
# 3. Daily Returns Distribution
# ─────────────────────────────────────────────────────────────
def plot_returns_distribution(df: pd.DataFrame, ticker: str = "STOCK") -> str:
    """Histogram + KDE of daily returns with VaR line."""
    returns = df["Close"].pct_change().dropna()
    var_95  = np.percentile(returns, 5)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax = axes[0]
    n, bins, patches = ax.hist(returns, bins=60, color=C["blue2"], edgecolor="white",
                               linewidth=0.3, alpha=0.8, density=True)
    for p, b in zip(patches, bins):
        if b < 0:
            p.set_facecolor(C["red"])
            p.set_alpha(0.6)

    ax.axvline(var_95,    color=C["red"],   linestyle="--", linewidth=1.5,
               label=f"95% VaR ({var_95:.2%})")
    ax.axvline(returns.mean(), color=C["green"], linestyle="--", linewidth=1.5,
               label=f"Mean ({returns.mean():.3%})")

    if SNS_AVAILABLE:
        sns.kdeplot(returns, ax=ax, color=C["blue"], linewidth=1.5)

    ax.set_title(f"{ticker}  —  Daily Returns Distribution")
    ax.set_xlabel("Daily Return")
    ax.set_ylabel("Density")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    # Cumulative return
    ax2 = axes[1]
    cum_ret = (1 + returns).cumprod() - 1
    ax2.plot(df.index[1:], cum_ret, color=C["teal"], linewidth=1.4)
    ax2.axhline(0, color=C["border"], linewidth=0.8)
    ax2.fill_between(df.index[1:], cum_ret, 0,
                     where=cum_ret >= 0, alpha=0.15, color=C["green"])
    ax2.fill_between(df.index[1:], cum_ret, 0,
                     where=cum_ret < 0,  alpha=0.15, color=C["red"])
    ax2.set_title(f"{ticker}  —  Cumulative Return")
    ax2.set_ylabel("Cumulative Return")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax2.grid(True, linestyle="--", alpha=0.4)

    _add_watermark(ax2)
    fig.patch.set_facecolor(C["light"])
    fig.suptitle(f"{ticker}  Return Analysis", fontweight="bold", y=1.01)
    return _save(fig, f"{ticker}_returns.png")


# ─────────────────────────────────────────────────────────────
# 4. Bollinger Bands
# ─────────────────────────────────────────────────────────────
def plot_bollinger_bands(df: pd.DataFrame, ticker: str = "STOCK") -> str:
    """Closing price with Bollinger Bands."""
    close = df["Close"]
    ma20  = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    upper = ma20 + 2 * std20
    lower = ma20 - 2 * std20

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df.index, close, color=C["blue"], linewidth=1, label="Close")
    ax.plot(df.index, ma20,  color=C["amber"], linewidth=1.2, linestyle="--", label="MA20")
    ax.plot(df.index, upper, color=C["red"],   linewidth=0.8, linestyle=":", label="Upper Band (+2σ)")
    ax.plot(df.index, lower, color=C["green"], linewidth=0.8, linestyle=":", label="Lower Band (-2σ)")
    ax.fill_between(df.index, upper, lower, alpha=0.07, color=C["slate"])

    ax.set_title(f"{ticker}  —  Bollinger Bands (20-day, 2σ)", fontweight="bold")
    ax.set_ylabel("Price (USD)")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.2f}"))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    _add_watermark(ax)
    fig.patch.set_facecolor(C["light"])
    return _save(fig, f"{ticker}_bollinger_bands.png")


# ─────────────────────────────────────────────────────────────
# 5. RSI Chart
# ─────────────────────────────────────────────────────────────
def plot_rsi(df: pd.DataFrame, ticker: str = "STOCK") -> str:
    """Price + RSI(14) dual-panel chart."""
    close = df["Close"]
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rsi   = 100 - (100 / (1 + gain / (loss + 1e-9)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})

    ax1.plot(df.index, close, color=C["blue"], linewidth=1.2)
    ax1.set_title(f"{ticker}  —  Price & RSI(14)", fontweight="bold")
    ax1.set_ylabel("Price (USD)")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.2f}"))
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(df.index, rsi, color=C["teal"], linewidth=1)
    ax2.axhline(70, color=C["red"],   linestyle="--", linewidth=0.8, label="Overbought (70)")
    ax2.axhline(30, color=C["green"], linestyle="--", linewidth=0.8, label="Oversold (30)")
    ax2.axhline(50, color=C["border"],linestyle="-",  linewidth=0.5)
    ax2.fill_between(df.index, rsi, 70, where=rsi > 70, alpha=0.15, color=C["red"])
    ax2.fill_between(df.index, rsi, 30, where=rsi < 30, alpha=0.15, color=C["green"])
    ax2.set_ylabel("RSI")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.4)
    _add_watermark(ax2)
    fig.patch.set_facecolor(C["light"])
    return _save(fig, f"{ticker}_rsi.png")


# ─────────────────────────────────────────────────────────────
# 6. Correlation Heatmap
# ─────────────────────────────────────────────────────────────
def plot_correlation_heatmap(stocks: dict) -> str:
    """Multi-stock return correlation heatmap."""
    # Build close price matrix
    close_df = pd.DataFrame({t: d["Close"] for t, d in stocks.items()})
    corr     = close_df.pct_change().dropna().corr()

    fig, ax = plt.subplots(figsize=(max(8, len(stocks) * 1.5),
                                    max(6, len(stocks) * 1.2)))

    if SNS_AVAILABLE:
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(
            corr, ax=ax, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, vmin=-1, vmax=1,
            linewidths=0.5, linecolor=C["border"],
            annot_kws={"size": 10, "weight": "bold"},
            cbar_kws={"shrink": 0.8},
        )
    else:
        im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.index)))
        ax.set_xticklabels(corr.columns)
        ax.set_yticklabels(corr.index)
        for i in range(len(corr)):
            for j in range(len(corr.columns)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                        fontsize=9, color="black")
        plt.colorbar(im, ax=ax, shrink=0.8)

    ax.set_title("Multi-Stock Return Correlation Matrix", fontweight="bold", pad=15)
    fig.patch.set_facecolor(C["light"])
    return _save(fig, "correlation_heatmap.png")


# ─────────────────────────────────────────────────────────────
# 7. Backtesting Results
# ─────────────────────────────────────────────────────────────
def plot_backtest_results(backtest_result: dict) -> str:
    """Portfolio value vs Buy-and-Hold comparison."""
    ticker    = backtest_result["ticker"]
    port_df   = backtest_result["portfolio_df"]
    bh_series = backtest_result["bh_series"]
    trades_df = backtest_result["trades_df"]
    metrics   = backtest_result["metrics"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.1})

    port_val = port_df["PortfolioValue"].dropna()
    ax1.plot(port_val.index, port_val, color=C["blue"],  linewidth=1.4, label="MA Crossover Strategy")
    ax1.plot(bh_series.index, bh_series, color=C["amber"], linewidth=1.2,
             linestyle="--", label="Buy & Hold")

    # Mark buy/sell trades
    if not trades_df.empty and "date" in trades_df.columns:
        buys  = trades_df[trades_df["type"] == "BUY"]
        sells = trades_df[trades_df["type"] == "SELL"]
        for _, t in buys.iterrows():
            if t["date"] in port_val.index:
                ax1.axvline(t["date"], color=C["green"], linewidth=0.5, alpha=0.4)
        for _, t in sells.iterrows():
            if t["date"] in port_val.index:
                ax1.axvline(t["date"], color=C["red"], linewidth=0.5, alpha=0.4)

    ax1.set_title(f"{ticker}  —  Backtesting: MA Crossover vs Buy & Hold",
                  fontweight="bold")
    ax1.set_ylabel("Portfolio Value (USD)")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    # Metric annotations
    text = (f"Strategy Return: {metrics['total_return_pct']:+.1f}%  |  "
            f"Buy & Hold: {metrics['buy_hold_return_pct']:+.1f}%  |  "
            f"Sharpe: {metrics['sharpe_ratio']:.2f}  |  "
            f"Max DD: {metrics['max_drawdown_pct']:.1f}%  |  "
            f"Trades: {metrics['total_trades']}")
    ax1.text(0.01, 0.02, text, transform=ax1.transAxes, fontsize=8,
             color=C["subtext"], va="bottom")

    # Drawdown panel
    roll_max  = port_val.cummax()
    drawdown  = (port_val - roll_max) / roll_max * 100
    ax2.fill_between(drawdown.index, drawdown, 0, alpha=0.4, color=C["red"])
    ax2.plot(drawdown.index, drawdown, color=C["red"], linewidth=0.8)
    ax2.set_ylabel("Drawdown %")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.grid(True, linestyle="--", alpha=0.4)
    _add_watermark(ax2)
    fig.patch.set_facecolor(C["light"])
    return _save(fig, f"{ticker}_backtest.png")


# ─────────────────────────────────────────────────────────────
# 8. LSTM Prediction Chart
# ─────────────────────────────────────────────────────────────
def plot_lstm_prediction(
    df: pd.DataFrame,
    lstm_result: dict,
    forecast_df: pd.DataFrame = None,
) -> str:
    """Actual vs Predicted prices + optional future forecast."""
    ticker  = lstm_result["ticker"]
    preds   = lstm_result["predictions"]
    actuals = lstm_result["actuals"]
    dates   = lstm_result["test_dates"]

    fig, ax = plt.subplots(figsize=(14, 6))

    # Full history (light)
    ax.plot(df.index, df["Close"], color=C["border"], linewidth=0.8, alpha=0.6,
            label="Historical Price")

    # Actuals on test window
    ax.plot(dates[:len(actuals)], actuals, color=C["blue"], linewidth=1.4,
            label="Actual (Test Set)")

    # Predictions
    ax.plot(dates[:len(preds)], preds, color=C["amber"], linewidth=1.4,
            linestyle="--", label=f"LSTM Predicted")

    # Future forecast
    if forecast_df is not None and len(forecast_df) > 0:
        ax.plot(forecast_df.index, forecast_df["Predicted_Close"],
                color=C["teal"], linewidth=1.4, linestyle="-.",
                label="Forecast (Future)")
        ax.fill_between(forecast_df.index,
                        forecast_df["Lower_CI"],
                        forecast_df["Upper_CI"],
                        alpha=0.15, color=C["teal"], label="95% CI")

    conf = lstm_result.get("confidence_pct", "N/A")
    ax.set_title(f"{ticker}  —  LSTM Price Prediction  |  Confidence: {conf}%",
                 fontweight="bold")
    ax.set_ylabel("Price (USD)")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.2f}"))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    disclaimer = "⚠  Educational only — not financial advice. Accuracy not guaranteed."
    ax.text(0.5, -0.07, disclaimer, transform=ax.transAxes, ha="center",
            fontsize=8, color=C["red"], alpha=0.8, style="italic")
    fig.patch.set_facecolor(C["light"])
    return _save(fig, f"{ticker}_lstm_prediction.png")


# ─────────────────────────────────────────────────────────────
# 9. Sentiment Overview
# ─────────────────────────────────────────────────────────────
def plot_sentiment_overview(sentiment_df: pd.DataFrame) -> str:
    """Bar chart of sentiment distribution by ticker."""
    grouped = sentiment_df.groupby(["ticker", "sentiment_label"]).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    bar_colors = {
        "POSITIVE": C["green"],
        "NEUTRAL":  C["amber"],
        "NEGATIVE": C["red"],
    }
    for label in ["POSITIVE", "NEUTRAL", "NEGATIVE"]:
        if label in grouped.columns:
            grouped[label].plot(kind="bar", ax=ax, color=bar_colors[label],
                                label=label, alpha=0.85, width=0.25,
                                position={"POSITIVE": 2, "NEUTRAL": 1, "NEGATIVE": 0}[label])

    ax.set_title("Sentiment Analysis — Headline Distribution by Ticker", fontweight="bold")
    ax.set_xlabel("Ticker")
    ax.set_ylabel("Headline Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="Sentiment")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.patch.set_facecolor(C["light"])
    return _save(fig, "sentiment_overview.png")


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from data_fetcher import fetch_stock_data, fetch_multiple_stocks
    from data_cleaner  import clean_stock_data

    df = clean_stock_data(fetch_stock_data("AAPL", "2022-01-01", "2024-01-01"), "AAPL")

    p1 = plot_price_history(df, "AAPL")
    p2 = plot_moving_averages(df, "AAPL")
    p3 = plot_returns_distribution(df, "AAPL")
    p4 = plot_bollinger_bands(df, "AAPL")
    p5 = plot_rsi(df, "AAPL")

    stocks_raw = fetch_multiple_stocks(["AAPL", "MSFT", "GOOGL", "TSLA"],
                                       "2022-01-01", "2024-01-01")
    stocks = {t: clean_stock_data(d, t) for t, d in stocks_raw.items()}
    p6 = plot_correlation_heatmap(stocks)

    print("Charts generated:")
    for p in [p1, p2, p3, p4, p5, p6]:
        print(" ", p)

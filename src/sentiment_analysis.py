# ============================================================
# src/sentiment_analysis.py — News Sentiment Analysis
# Stock Market Data Analyzer
# ============================================================
"""
Analyses financial news headlines using VADER (Valence Aware
Dictionary and sEntiment Reasoner) — a rule-based sentiment
analyser specifically tuned for social media / news text.

WHY SENTIMENT MATTERS:
  Markets are driven by human psychology.  Positive headlines
  (earnings beats, new products) push prices up; negative ones
  (lawsuits, missed guidance) push prices down.  Quantifying
  sentiment helps explain price moves that fundamentals alone
  cannot explain.

APPROACH:
  1. Load sample/local headlines (data/sample_headlines.json)
  2. Score each headline with VADER → compound score [-1 to +1]
  3. Aggregate by ticker and date
  4. Return sentiment signals that can be overlaid on price charts

NOTE: For a production system you would use News API, Benzinga,
      or Twitter Streaming.  We use sample data so this works
      with zero API keys.
"""

import json
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

from utils import get_logger, load_config, PROJECT_ROOT

logger = get_logger("sentiment_analysis")
cfg    = load_config()


# ─────────────────────────────────────────────────────────────
# 1. Initialise Analyser
# ─────────────────────────────────────────────────────────────
def _get_analyser():
    if VADER_AVAILABLE:
        return SentimentIntensityAnalyzer()
    logger.warning("vaderSentiment not installed — using fallback keyword scorer")
    return None


# ─────────────────────────────────────────────────────────────
# 2. Fallback Keyword Scorer (no dependencies required)
# ─────────────────────────────────────────────────────────────
_POSITIVE_WORDS = {
    "record", "surges", "beats", "growth", "optimism", "rally",
    "strong", "reaccelerates", "profit", "dividend", "upgrade",
    "expands", "launches", "approval", "exceeds"
}
_NEGATIVE_WORDS = {
    "disappoint", "miss", "antitrust", "scrutiny", "worried",
    "pressure", "decline", "layoffs", "costs", "fraud", "downgrade",
    "warns", "cuts", "shortage", "recall", "fails"
}

def _fallback_score(text: str) -> dict:
    """
    Simple keyword-based sentiment scoring.
    Returns a dict mimicking VADER's output format.
    """
    words = set(text.lower().split())
    pos = len(words & _POSITIVE_WORDS)
    neg = len(words & _NEGATIVE_WORDS)
    compound = (pos - neg) / max(pos + neg, 1)
    compound = max(-1.0, min(1.0, compound))
    return {
        "neg": neg / max(pos + neg, 1),
        "neu": 0.0,
        "pos": pos / max(pos + neg, 1),
        "compound": compound,
    }


# ─────────────────────────────────────────────────────────────
# 3. Score a Single Headline
# ─────────────────────────────────────────────────────────────
def score_headline(text: str, analyser=None) -> dict:
    """Returns VADER scores for a single headline string."""
    if analyser is not None:
        return analyser.polarity_scores(text)
    return _fallback_score(text)


# ─────────────────────────────────────────────────────────────
# 4. Score All Headlines from JSON File
# ─────────────────────────────────────────────────────────────
def analyse_sentiment(
    headlines_path: str = None,
    ticker: str = None,
) -> pd.DataFrame:
    """
    Loads the sample headlines JSON, scores each headline,
    and returns a tidy DataFrame.

    Parameters
    ----------
    headlines_path : str   path to JSON file
    ticker         : str   if provided, filter to this ticker only

    Returns
    -------
    DataFrame with columns:
        date | ticker | headline | neg | neu | pos | compound | sentiment_label
    """
    if headlines_path is None:
        headlines_path = str(PROJECT_ROOT / "data" / "sample_headlines.json")

    path = Path(headlines_path)
    if not path.exists():
        logger.warning("Headlines file not found at %s — generating sample data", path)
        from data_fetcher import create_sample_headlines
        create_sample_headlines(str(path))

    with open(path, "r") as f:
        headlines = json.load(f)

    if ticker:
        headlines = [h for h in headlines if h.get("ticker", "").upper() == ticker.upper()]

    analyser = _get_analyser()
    rows = []
    for item in headlines:
        text    = item.get("headline", "")
        scores  = score_headline(text, analyser)
        compound = scores["compound"]

        if   compound >= 0.05:  label = "POSITIVE"
        elif compound <= -0.05: label = "NEGATIVE"
        else:                   label = "NEUTRAL"

        rows.append({
            "date":            item.get("date", ""),
            "ticker":          item.get("ticker", "").upper(),
            "headline":        text,
            "neg":             round(scores["neg"],      4),
            "neu":             round(scores.get("neu", 0.0), 4),
            "pos":             round(scores["pos"],      4),
            "compound":        round(compound,           4),
            "sentiment_label": label,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df.sort_values("date", inplace=True)

    logger.info("Scored %d headlines. Positive: %d | Neutral: %d | Negative: %d",
                len(df),
                (df["sentiment_label"] == "POSITIVE").sum(),
                (df["sentiment_label"] == "NEUTRAL").sum(),
                (df["sentiment_label"] == "NEGATIVE").sum())
    return df


# ─────────────────────────────────────────────────────────────
# 5. Aggregate Daily Sentiment Score
# ─────────────────────────────────────────────────────────────
def daily_sentiment(sentiment_df: pd.DataFrame, ticker: str = None) -> pd.DataFrame:
    """
    Aggregates headline-level scores to a daily sentiment signal
    (mean compound score per ticker per day).
    """
    df = sentiment_df.copy()
    if ticker:
        df = df[df["ticker"] == ticker.upper()]

    daily = (
        df.groupby(["ticker", "date"])["compound"]
        .mean()
        .reset_index()
        .rename(columns={"compound": "daily_sentiment"})
    )

    def label(x):
        if   x >= 0.05:  return "POSITIVE"
        elif x <= -0.05: return "NEGATIVE"
        else:            return "NEUTRAL"

    daily["signal"] = daily["daily_sentiment"].apply(label)
    return daily


# ─────────────────────────────────────────────────────────────
# 6. Sentiment Summary
# ─────────────────────────────────────────────────────────────
def sentiment_summary(sentiment_df: pd.DataFrame, ticker: str = None) -> dict:
    """High-level sentiment statistics for a ticker."""
    df = sentiment_df.copy()
    if ticker:
        df = df[df["ticker"] == ticker.upper()]

    if df.empty:
        return {"error": f"No sentiment data for {ticker}"}

    total    = len(df)
    positive = (df["sentiment_label"] == "POSITIVE").sum()
    negative = (df["sentiment_label"] == "NEGATIVE").sum()
    neutral  = total - positive - negative

    return {
        "ticker":            ticker or "ALL",
        "total_headlines":   int(total),
        "positive":          int(positive),
        "negative":          int(negative),
        "neutral":           int(neutral),
        "positive_pct":      round(positive / total * 100, 1),
        "negative_pct":      round(negative / total * 100, 1),
        "avg_compound":      round(float(df["compound"].mean()), 4),
        "overall_sentiment": "POSITIVE" if df["compound"].mean() > 0.05
                             else ("NEGATIVE" if df["compound"].mean() < -0.05
                             else "NEUTRAL"),
    }


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json as jsonlib
    from data_fetcher import create_sample_headlines
    create_sample_headlines()

    df = analyse_sentiment()
    print(df[["date", "ticker", "compound", "sentiment_label", "headline"]].to_string(index=False))
    print()
    for t in ["AAPL", "TSLA", "MSFT"]:
        print(jsonlib.dumps(sentiment_summary(df, t), indent=2))

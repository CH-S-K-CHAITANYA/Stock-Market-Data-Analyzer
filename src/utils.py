# ============================================================
# src/utils.py — Shared Utilities
# Stock Market Data Analyzer
# ============================================================
"""
Utility functions shared across all modules:
  - Project-wide logger setup
  - YAML config loader
  - Directory bootstrap
  - Date validation helpers
  - Terminal pretty-print helpers
"""

import os
import logging
import yaml
from pathlib import Path
from datetime import datetime

# ── Project root (one level above src/) ──────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────
# 1. Logger Factory
# ─────────────────────────────────────────────────────────────
def get_logger(name: str = "stock_analyzer") -> logging.Logger:
    """
    Returns a configured logger that writes to both the console
    and logs/app.log so every module gets identical formatting.
    """
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:           # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(logging.INFO)

    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_dir / "app.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ─────────────────────────────────────────────────────────────
# 2. Config Loader
# ─────────────────────────────────────────────────────────────
def load_config(path: str = None) -> dict:
    """
    Loads config/config.yaml and returns a Python dict.
    Falls back to sensible defaults if the file is missing.
    """
    if path is None:
        path = PROJECT_ROOT / "config" / "config.yaml"

    try:
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
        return cfg
    except FileNotFoundError:
        # Return minimal defaults so the rest of the code still runs
        return {
            "stocks": {
                "default_tickers": ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"],
                "default_start": "2022-01-01",
                "default_end": "2024-12-31",
                "benchmark": "SPY",
            },
            "risk": {"var_confidence": 0.95, "risk_free_rate": 0.05},
            "lstm": {"sequence_length": 60, "epochs": 20, "prediction_days": 30},
            "backtesting": {"initial_capital": 100_000, "commission": 0.001},
            "etl": {
                "raw_data_path": "data/raw/",
                "processed_data_path": "data/processed/",
                "database_path": "database/stocks.db",
            },
        }


# ─────────────────────────────────────────────────────────────
# 3. Directory Bootstrap
# ─────────────────────────────────────────────────────────────
def ensure_directories() -> None:
    """
    Creates every project directory that should exist before
    any module runs. Safe to call multiple times.
    """
    dirs = [
        "data/raw",
        "data/processed",
        "outputs",
        "reports",
        "images",
        "logs",
        "database",
        "models",
        "dashboards",
        "notebooks",
        "docs",
    ]
    for d in dirs:
        (PROJECT_ROOT / d).mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# 4. Date Helpers
# ─────────────────────────────────────────────────────────────
def validate_date(date_str: str, fmt: str = "%Y-%m-%d") -> bool:
    """Returns True if date_str matches the given format."""
    try:
        datetime.strptime(date_str, fmt)
        return True
    except ValueError:
        return False


def today_str(fmt: str = "%Y-%m-%d") -> str:
    """Returns today's date as a formatted string."""
    return datetime.today().strftime(fmt)


# ─────────────────────────────────────────────────────────────
# 5. Pretty Terminal Helpers
# ─────────────────────────────────────────────────────────────
def print_banner(title: str, width: int = 60) -> None:
    """Prints a clean section banner in the terminal."""
    border = "═" * width
    print(f"\n{border}")
    print(f"  {title}")
    print(f"{border}\n")


def print_section(title: str, width: int = 50) -> None:
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")


def format_currency(value: float) -> str:
    """Format a number as USD currency string."""
    return f"${value:,.2f}"


def format_pct(value: float) -> str:
    """Format a decimal as a percentage string."""
    return f"{value * 100:.2f}%"


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger = get_logger("utils")
    cfg = load_config()
    ensure_directories()
    print_banner("Stock Market Data Analyzer — Utils Module OK")
    logger.info("Config loaded. Tickers: %s", cfg["stocks"]["default_tickers"])
    print(f"Today: {today_str()}")
    print(f"Currency test: {format_currency(12345.6789)}")
    print(f"Percent  test: {format_pct(0.0752)}")

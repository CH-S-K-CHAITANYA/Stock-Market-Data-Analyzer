# ============================================================
# src/lstm_predictor.py — LSTM Stock Price Forecasting
# Stock Market Data Analyzer
# ============================================================
"""
LSTM (Long Short-Term Memory) neural network for stock price forecasting.

WHY LSTM?
  Traditional time-series models (ARIMA) can't capture long-range
  dependencies in data.  LSTMs are a special type of Recurrent Neural
  Network (RNN) with "memory cells" that can learn patterns over many
  timesteps — ideal for financial time series.

HOW IT WORKS:
  1. Normalise closing prices to [0,1] using MinMaxScaler
  2. Create sequences: 60 days of history → predict next day's price
  3. Train LSTM model (2 LSTM layers + dropout for regularisation)
  4. Predict on test set and inverse-transform back to USD
  5. Calculate confidence score based on RMSE vs. naive baseline

IMPORTANT DISCLAIMER:
  Stock price prediction is inherently uncertain.  This model is for
  educational and demonstrative purposes ONLY.  Do NOT use these
  predictions to make real investment decisions.

Student laptop friendly:
  - Uses TensorFlow/Keras (free, runs on CPU)
  - Sequence length 60 days, 20 epochs max
  - ~2-5 minutes training time on CPU
  - Falls back to a simple linear trend if TF is not installed
"""

import warnings
import os
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # suppress TF C++ logging

try:
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from utils import get_logger, load_config, PROJECT_ROOT
import joblib

logger = get_logger("lstm_predictor")
cfg    = load_config()

SEQ_LEN      = cfg["lstm"]["sequence_length"]
EPOCHS       = cfg["lstm"]["epochs"]
BATCH_SIZE   = cfg["lstm"]["batch_size"]
PRED_DAYS    = cfg["lstm"]["prediction_days"]
TRAIN_SPLIT  = cfg["lstm"]["train_split"]
MODELS_DIR   = PROJECT_ROOT / "models"


# ─────────────────────────────────────────────────────────────
# 1. Data Preparation
# ─────────────────────────────────────────────────────────────
def prepare_sequences(prices: np.ndarray, seq_len: int):
    """
    Creates overlapping windows of (seq_len) days as X
    and the next day price as y.

    Input:  [p1, p2, p3, ... pN]   (normalised)
    Output: X shape = (N-seq_len, seq_len, 1)
            y shape = (N-seq_len,)
    """
    X, y = [], []
    for i in range(seq_len, len(prices)):
        X.append(prices[i - seq_len:i, 0])
        y.append(prices[i, 0])
    return np.array(X), np.array(y)


def prepare_data(df: pd.DataFrame, seq_len: int = SEQ_LEN, train_split: float = TRAIN_SPLIT):
    """
    Normalises close prices and splits into train/test sequences.
    Returns scaler (needed to inverse-transform predictions).
    """
    close = df["Close"].values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close)

    split  = int(len(scaled) * train_split)
    train  = scaled[:split]
    test   = scaled[split - seq_len:]   # include overlap for sequence construction

    X_train, y_train = prepare_sequences(train, seq_len)
    X_test,  y_test  = prepare_sequences(test,  seq_len)

    # Reshape for LSTM: (samples, timesteps, features)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test  = X_test.reshape(X_test.shape[0],  X_test.shape[1],  1)

    return X_train, y_train, X_test, y_test, scaler, split


# ─────────────────────────────────────────────────────────────
# 2. Build LSTM Model
# ─────────────────────────────────────────────────────────────
def build_lstm_model(seq_len: int = SEQ_LEN) -> "Sequential":
    """
    Two-layer LSTM architecture with Dropout regularisation.
    Designed to run efficiently on a CPU.
    """
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_len, 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    logger.info("LSTM model built: %d parameters", model.count_params())
    return model


# ─────────────────────────────────────────────────────────────
# 3. Train
# ─────────────────────────────────────────────────────────────
def train_model(
    df: pd.DataFrame,
    ticker: str = "STOCK",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    save: bool = True,
) -> dict:
    """
    Trains the LSTM model and returns a results dict including
    predictions, actuals, and performance metrics.
    """
    if not TF_AVAILABLE or not SKLEARN_AVAILABLE:
        logger.warning("TensorFlow/scikit-learn not available — using linear trend fallback")
        return _linear_trend_fallback(df, ticker)

    logger.info("[%s] Preparing LSTM data...", ticker)
    X_train, y_train, X_test, y_test, scaler, split = prepare_data(df)

    model = build_lstm_model(seq_len=SEQ_LEN)

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
        ReduceLROnPlateau(factor=0.5, patience=3, monitor="val_loss"),
    ]

    logger.info("[%s] Training LSTM (%d epochs, batch=%d)...", ticker, epochs, batch_size)
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=0,
    )

    # ── Predict on test set ────────────────────────────────────
    preds_scaled = model.predict(X_test, verbose=0)
    preds   = scaler.inverse_transform(preds_scaled).flatten()
    actuals = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    # ── Metrics ────────────────────────────────────────────────
    rmse = float(np.sqrt(mean_squared_error(actuals, preds)))
    mae  = float(mean_absolute_error(actuals, preds))
    mape = float(np.mean(np.abs((actuals - preds) / (actuals + 1e-9))) * 100)

    # Confidence score: 100% - MAPE, capped at [0, 100]
    confidence = float(max(0, min(100, 100 - mape)))

    logger.info("[%s] RMSE=%.4f | MAE=%.4f | MAPE=%.2f%% | Confidence=%.1f%%",
                ticker, rmse, mae, mape, confidence)

    # ── Save model & scaler ────────────────────────────────────
    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(MODELS_DIR / f"lstm_{ticker}.h5"))
        joblib.dump(scaler, str(MODELS_DIR / f"scaler_{ticker}.pkl"))
        logger.info("Model saved → models/lstm_%s.h5", ticker)

    # ── Align dates ────────────────────────────────────────────
    test_dates = df.index[split:split + len(preds)]

    return {
        "ticker":         ticker,
        "predictions":    preds,
        "actuals":        actuals,
        "test_dates":     test_dates,
        "rmse":           round(rmse, 4),
        "mae":            round(mae,  4),
        "mape_pct":       round(mape, 2),
        "confidence_pct": round(confidence, 1),
        "history":        history.history,
        "scaler":         scaler,
        "model":          model,
    }


# ─────────────────────────────────────────────────────────────
# 4. Future Price Forecast
# ─────────────────────────────────────────────────────────────
def forecast_future(
    df: pd.DataFrame,
    model,
    scaler,
    days: int = PRED_DAYS,
    seq_len: int = SEQ_LEN,
) -> pd.DataFrame:
    """
    Generates a N-day ahead price forecast using the trained model.
    Uses recursive (autoregressive) prediction: each predicted price
    feeds back into the sequence for the next prediction.
    """
    if not TF_AVAILABLE or not SKLEARN_AVAILABLE:
        return _forecast_fallback(df, days)

    close  = df["Close"].values.reshape(-1, 1)
    scaled = scaler.transform(close)

    # Start from the last seq_len days
    last_seq = scaled[-seq_len:].reshape(1, seq_len, 1)

    future_prices = []
    current_seq   = last_seq.copy()

    for _ in range(days):
        pred  = model.predict(current_seq, verbose=0)[0, 0]
        future_prices.append(pred)
        # Shift window: drop first, append new prediction
        current_seq = np.append(current_seq[:, 1:, :],
                                [[[pred]]], axis=1)

    future_prices = scaler.inverse_transform(
        np.array(future_prices).reshape(-1, 1)
    ).flatten()

    # Generate future business dates
    last_date    = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta("1D"), periods=days)

    forecast_df = pd.DataFrame({
        "Date":           future_dates,
        "Predicted_Close": future_prices,
    }).set_index("Date")

    # Add simple confidence interval (±1 stddev of recent residuals)
    recent_vol = df["Close"].pct_change().dropna().tail(21).std()
    forecast_df["Upper_CI"] = forecast_df["Predicted_Close"] * (1 + 2 * recent_vol)
    forecast_df["Lower_CI"] = forecast_df["Predicted_Close"] * (1 - 2 * recent_vol)

    logger.info("[%s] Generated %d-day forecast | range: $%.2f – $%.2f",
                "STOCK", days, float(future_prices.min()), float(future_prices.max()))
    return forecast_df


# ─────────────────────────────────────────────────────────────
# 5. Fallback (no TensorFlow) — Linear Trend
# ─────────────────────────────────────────────────────────────
def _linear_trend_fallback(df: pd.DataFrame, ticker: str) -> dict:
    """
    Simple linear regression trend as LSTM fallback.
    Demonstrates the concept without TF dependency.
    """
    prices = df["Close"].values
    x      = np.arange(len(prices))
    coeffs = np.polyfit(x, prices, deg=1)
    trend  = np.poly1d(coeffs)

    split   = int(len(prices) * TRAIN_SPLIT)
    actuals = prices[split:]
    preds   = trend(np.arange(split, len(prices)))

    rmse = float(np.sqrt(np.mean((actuals - preds) ** 2)))
    mape = float(np.mean(np.abs((actuals - preds) / (actuals + 1e-9))) * 100)

    return {
        "ticker":         ticker,
        "predictions":    preds,
        "actuals":        actuals,
        "test_dates":     df.index[split:],
        "rmse":           round(rmse, 4),
        "mae":            round(float(np.mean(np.abs(actuals - preds))), 4),
        "mape_pct":       round(mape, 2),
        "confidence_pct": round(max(0, 100 - mape), 1),
        "model_type":     "LinearTrend (TF not installed)",
        "scaler":         None,
        "model":          coeffs,
    }


def _forecast_fallback(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Linear trend extrapolation when TF is not available."""
    prices  = df["Close"].values
    x       = np.arange(len(prices))
    coeffs  = np.polyfit(x, prices, deg=1)
    x_fut   = np.arange(len(prices), len(prices) + days)
    future  = np.poly1d(coeffs)(x_fut)

    last_date    = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta("1D"), periods=days)

    return pd.DataFrame({
        "Predicted_Close": future,
        "Upper_CI": future * 1.05,
        "Lower_CI": future * 0.95,
    }, index=future_dates)


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from data_fetcher import fetch_stock_data
    from data_cleaner  import clean_stock_data

    df  = clean_stock_data(fetch_stock_data("AAPL", "2021-01-01", "2024-01-01"), "AAPL")
    res = train_model(df, "AAPL", epochs=5, save=False)   # epochs=5 for quick test

    print(f"\n{'─'*50}")
    print(f"  LSTM Results — AAPL")
    print(f"{'─'*50}")
    print(f"  RMSE           : {res['rmse']}")
    print(f"  MAPE           : {res['mape_pct']}%")
    print(f"  Confidence     : {res['confidence_pct']}%")

    if res.get("model") is not None and TF_AVAILABLE:
        fc = forecast_future(df, res["model"], res["scaler"], days=10)
        print(f"\n  30-day forecast (first 10 rows):")
        print(fc.to_string())

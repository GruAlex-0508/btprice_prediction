#!/usr/bin/env python3
"""Predict and compare the current BTCUSDT price using a trained LSTM checkpoint."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

import fetch_data
from btc_lstm import (
    BitcoinLSTM,
    DEFAULT_WINDOW_STEPS,
    INTERVAL_SECONDS,
    load_candle_features,
    normalize_candle_window,
)

HISTORY_DAYS = 60
INTERVAL_MS = INTERVAL_SECONDS * 1000


def prediction_range(now: datetime) -> tuple[int, int]:
    """Return aligned Binance candle timestamps for the last 60 days through 5 minutes ago."""
    start = now - timedelta(days=HISTORY_DAYS)
    end = now - timedelta(seconds=INTERVAL_SECONDS)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    return start_ms - start_ms % INTERVAL_MS, end_ms - end_ms % INTERVAL_MS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/BTCUSDT_recent_5m.csv"),
        help="save the fetched 60-day candle window here",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/btc_lstm.pkl"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    window_steps = int(checkpoint["window_steps"])
    if window_steps != DEFAULT_WINDOW_STEPS:
        raise ValueError(
            f"Checkpoint uses a {window_steps:,}-candle window; "
            f"the 60-day model requires {DEFAULT_WINDOW_STEPS:,} candles. "
            "Run train.py to continue training with the 60-day window first."
        )

    start_ms, end_ms = prediction_range(datetime.now(timezone.utc))
    print("Fetching the last 60 days of 5-minute BTCUSDT candles...")
    candles = fetch_data.download_candles(start_ms, end_ms)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    filled_count = fetch_data.write_candles(args.data, candles)
    print(f"Saved fetched candles to {args.data} ({filled_count:,} missing intervals filled).")
    candles = load_candle_features(args.data)
    if len(candles) < window_steps:
        raise ValueError(
            f"Need at least {window_steps:,} candles; found {len(candles):,}"
        )

    model = BitcoinLSTM(
        hidden_size=int(checkpoint["hidden_size"]),
        num_layers=int(checkpoint["num_layers"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    window = candles[-window_steps:]
    normalized_window, base_price = normalize_candle_window(window)
    inputs = torch.as_tensor(normalized_window, device=device).view(
        1, window_steps, -1
    )
    with torch.no_grad():
        predicted_relative = model(inputs).item()
    predicted_open = (predicted_relative + 1) * base_price
    real_price = fetch_data.request_ticker_price()
    absolute_error = abs(predicted_open - real_price)
    percentage_error = absolute_error / real_price * 100
    print(f"Predicted BTCUSDT next 5-minute open: {predicted_open:.2f} USDT")
    print(f"Real BTCUSDT price: {real_price:.2f} USDT")
    print(
        f"Absolute error: {absolute_error:.2f} USDT "
        f"({percentage_error:.4f}%)"
    )


if __name__ == "__main__":
    main()

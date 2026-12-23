
"""LSTM model and CSV helpers for BTC 5-minute price prediction."""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn


INTERVAL_SECONDS = 5 * 60
# 60 days of five-minute candles
DEFAULT_WINDOW_STEPS = 60 * 24 * 60 * 60 // INTERVAL_SECONDS

DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 2
DEFAULT_DROPOUT = 0.2
CANDLE_FEATURE_COUNT = 5


class BitcoinLSTM(nn.Module):
    """LSTM that predicts the next open price from OHLCV candle features."""

    def __init__(
        self,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        num_layers: int = DEFAULT_NUM_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
    ):
        super().__init__()

        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be between 0 and 1")

        self.lstm = nn.LSTM(
            input_size=CANDLE_FEATURE_COUNT,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.normalization = nn.LayerNorm(hidden_size)

        self.output = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3:
            raise ValueError(
                "Expected input shape (batch_size, sequence_length, 5)"
            )

        if sequence.shape[-1] != CANDLE_FEATURE_COUNT:
            raise ValueError(
                "Expected five candle features: open, high, low, close, volume"
            )

        outputs, _ = self.lstm(sequence)

        # Use the final timestep's hidden representation.
        final_output = outputs[:, -1, :]

        final_output = self.normalization(final_output)

        # Predict the next open price relative to the window's base price.
        return self.output(final_output)


def load_candle_features(path: Path) -> np.ndarray:
    """Load and validate open, high, low, close, and volume candle features."""

    features: list[list[float]] = []
    previous_timestamp: datetime | None = None

    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)

        required_fields = {"open", "high", "low", "close", "volume"}
        if not reader.fieldnames or not required_fields.issubset(reader.fieldnames):
            raise ValueError(
                f"{path} must contain open, high, low, close, and volume columns"
            )

        has_timestamp = "timestamp" in reader.fieldnames

        for row_number, row in enumerate(reader, start=2):
            try:
                candle = [float(row[name]) for name in ("open", "high", "low", "close", "volume")]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid candle feature on CSV row {row_number}"
                ) from error

            if any(not math.isfinite(value) for value in candle):
                raise ValueError(
                    f"Candle features on CSV row {row_number} must be finite"
                )
            if any(value <= 0 for value in candle[:4]):
                raise ValueError(
                    f"OHLC prices on CSV row {row_number} must be positive"
                )
            if candle[4] < 0:
                raise ValueError(
                    f"Volume on CSV row {row_number} must be non-negative"
                )

            if has_timestamp:
                try:
                    timestamp = datetime.fromisoformat(
                        row["timestamp"].replace("Z", "+00:00")
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid timestamp on CSV row {row_number}"
                    ) from error

                if previous_timestamp is not None:
                    try:
                        elapsed = (
                            timestamp - previous_timestamp
                        ).total_seconds()
                    except TypeError as error:
                        raise ValueError(
                            "CSV timestamps must consistently use "
                            "either timezone-aware or timezone-naive values"
                        ) from error

                    if elapsed != INTERVAL_SECONDS:
                        raise ValueError(
                            f"Expected consecutive 5-minute candles "
                            f"at CSV row {row_number}; "
                            f"found a {elapsed:g}-second interval"
                        )

                previous_timestamp = timestamp

            features.append(candle)

    if not features:
        raise ValueError(f"No candle rows found in {path}")

    return np.asarray(features, dtype=np.float32)


def normalize_candle_window(window: np.ndarray) -> tuple[np.ndarray, float]:
    """Normalize OHLC relative to the first open and volume relative to mean volume."""
    if window.ndim != 2 or window.shape[1] != CANDLE_FEATURE_COUNT:
        raise ValueError(
            "Expected candle window shape (window_steps, 5)"
        )

    base_price = float(window[0, 0])
    normalized = np.empty_like(window, dtype=np.float32)
    normalized[:, :4] = window[:, :4] / base_price - 1.0

    volume_scale = float(np.mean(window[:, 4]))
    if not math.isfinite(volume_scale) or volume_scale <= 0:
        volume_scale = 1.0
    normalized[:, 4] = window[:, 4] / volume_scale - 1.0
    return normalized, base_price


def normalize_candle_window_tensor(window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize a GPU/CPU OHLCV window for one training or prediction input."""
    if window.ndim != 2 or window.shape[1] != CANDLE_FEATURE_COUNT:
        raise ValueError("Expected candle window shape (window_steps, 5)")

    base_price = window[0, 0]
    normalized = torch.empty_like(window)
    normalized[:, :4] = window[:, :4] / base_price - 1.0

    volume_scale = window[:, 4].mean()
    if not torch.isfinite(volume_scale).item() or volume_scale.item() <= 0:
        volume_scale = torch.ones((), device=window.device, dtype=window.dtype)
    normalized[:, 4] = window[:, 4] / volume_scale - 1.0
    return normalized, base_price


def load_open_prices(path: Path) -> np.ndarray:
    """Load open prices for backward-compatible callers."""
    return load_candle_features(path)[:, 0]

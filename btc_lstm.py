
"""LSTM model and CSV helpers for BTC 5-minute price prediction."""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn


# 288 five-minute candles = 24 hours
INTERVAL_SECONDS = 5 * 60
DEFAULT_WINDOW_STEPS = 288

DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 2
DEFAULT_DROPOUT = 0.2


class BitcoinLSTM(nn.Module):
    """LSTM that predicts the next open price relative to the window's base price."""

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
            input_size=1,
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
                "Expected input shape (batch_size, sequence_length, 1)"
            )

        if sequence.shape[-1] != 1:
            raise ValueError("Expected exactly one input feature: open price")

        outputs, _ = self.lstm(sequence)

        # Use the final timestep's hidden representation.
        final_output = outputs[:, -1, :]

        final_output = self.normalization(final_output)

        # Predict the next open price relative to the window's base price.
        return self.output(final_output)


def load_open_prices(path: Path) -> np.ndarray:
    """Load and validate BTC open prices from a CSV file."""

    prices: list[float] = []
    previous_timestamp: datetime | None = None

    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)

        if not reader.fieldnames or "open" not in reader.fieldnames:
            raise ValueError(
                f"{path} must be a CSV containing an 'open' column"
            )

        has_timestamp = "timestamp" in reader.fieldnames

        for row_number, row in enumerate(reader, start=2):
            try:
                price = float(row["open"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid open price on CSV row {row_number}"
                ) from error

            if not math.isfinite(price) or price <= 0:
                raise ValueError(
                    f"Open price on CSV row {row_number} "
                    "must be finite and positive"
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

            prices.append(price)

    if not prices:
        raise ValueError(f"No price rows found in {path}")

    return np.asarray(prices, dtype=np.float32)

#!/usr/bin/env python3
"""Online one-step-ahead LSTM training over historical 5-minute BTC candles."""

from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from btc_lstm import (
    BitcoinLSTM,
    DEFAULT_WINDOW_STEPS,
    load_candle_features,
    normalize_candle_window_tensor,
)


def save_checkpoint(
    path: Path,
    model: BitcoinLSTM,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    training_steps: int,
    last_trained_timestamp: str | None = None,
    last_data_timestamp: str | None = None,
    last_trained_index: int | None = None,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_steps": training_steps,
            "last_trained_timestamp": last_trained_timestamp,
            "last_data_timestamp": last_data_timestamp,
            "last_trained_index": last_trained_index,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "window_steps": args.window_steps,
            "feature": "OHLCV normalized relative to window open and mean volume",
        },
        path,
    )


def restore_checkpoint(
    checkpoint: dict[str, Any],
    model: BitcoinLSTM,
    optimizer: torch.optim.Optimizer,
) -> int:
    model.load_state_dict(checkpoint["state_dict"])
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return int(checkpoint.get("training_steps", 0))


def checkpoint_matches_model(checkpoint: dict[str, Any], model: BitcoinLSTM) -> bool:
    checkpoint_state = checkpoint.get("state_dict")
    if not isinstance(checkpoint_state, dict):
        raise ValueError("Invalid checkpoint: missing model state dictionary")

    model_state = model.state_dict()
    if model_state.keys() != checkpoint_state.keys():
        return False
    return all(
        isinstance(checkpoint_state[name], torch.Tensor)
        and checkpoint_state[name].shape == tensor.shape
        for name, tensor in model_state.items()
    )


def select_device(requested_device: str) -> torch.device:
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            cuda_version = torch.version.cuda or "a CUDA-enabled"
            raise RuntimeError(
                f"CUDA was requested, but it is unavailable. This PyTorch build "
                f"uses CUDA {cuda_version}; install a compatible NVIDIA driver "
                "or a matching PyTorch build, or pass --device cpu."
            )
        return torch.device("cuda")
    return torch.device("cpu")


def load_candle_timestamps(path: Path) -> list[str]:
    """Load candle timestamps in the same order as load_candle_features()."""
    timestamps: list[str] = []
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or "timestamp" not in reader.fieldnames:
            return timestamps
        for row in reader:
            timestamps.append(str(row["timestamp"]))
    return timestamps


def find_resume_target_index(
    timestamps: list[str],
    window_steps: int,
    last_trained_timestamp: str | None,
    last_trained_index: int | None = None,
) -> int:
    """Return the first target-candle index not covered by the checkpoint."""
    if (
        last_trained_index is not None
        and 0 <= last_trained_index < len(timestamps)
        and timestamps[last_trained_index] == last_trained_timestamp
    ):
        return max(window_steps, last_trained_index + 1)
    if last_trained_timestamp is None:
        return window_steps
    try:
        last_index = timestamps.index(last_trained_timestamp)
    except ValueError:
        return window_steps
    return max(window_steps, last_index + 1)


def save_plot(
    path: Path,
    actual_prices: deque[torch.Tensor],
    predicted_prices: deque[torch.Tensor],
) -> None:
    actual = torch.stack(tuple(actual_prices)).cpu().numpy()
    predicted = torch.stack(tuple(predicted_prices)).cpu().numpy()
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(actual, label="Actual open")
    axis.plot(predicted, label="Predicted open")
    axis.set(title="BTCUSDT 5-minute online training", xlabel="Recent training step", ylabel="Price (USDT)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/BTCUSDT_5m.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--window-steps", type=int, default=DEFAULT_WINDOW_STEPS)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="number of chronological target candles per training update (default: 1)",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="training device (default: cuda; use cpu to explicitly opt out)",
    )
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--max-steps", type=int, help="optional limit for a short test run")
    args = parser.parse_args()
    if (
        args.window_steps < 1
        or args.hidden_size < 1
        or args.num_layers < 1
        or args.batch_size < 1
    ):
        parser.error(
            "window steps, hidden size, layer count, and batch size must be positive"
        )
    if args.report_every < 1 or (
        args.learning_rate is not None and args.learning_rate <= 0
    ):
        parser.error("report interval and learning rate must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")

    try:
        device = select_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "btc_lstm.pkl"
    plot_path = args.output_dir / "training_progress.png"

    checkpoint: dict[str, Any] | None = None
    if checkpoint_path.is_file():
        loaded_checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        if not isinstance(loaded_checkpoint, dict):
            raise ValueError(f"Invalid training checkpoint: {checkpoint_path}")
        checkpoint = loaded_checkpoint
        args.hidden_size = int(checkpoint["hidden_size"])
        args.num_layers = int(checkpoint["num_layers"])
        args.dropout = float(checkpoint["dropout"])

    candles = load_candle_features(args.data)
    if len(candles) <= args.window_steps:
        raise ValueError(
            f"Need more than {args.window_steps:,} candles; found {len(candles):,}"
        )
    timestamps = load_candle_timestamps(args.data)
    if len(timestamps) and len(timestamps) != len(candles):
        raise ValueError(
            f"Candle timestamp count ({len(timestamps):,}) does not match "
            f"candle count ({len(candles):,})"
        )

    candle_tensor = torch.as_tensor(candles, device=device)
    open_prices = candle_tensor[:, 0]
    model = BitcoinLSTM(args.hidden_size, args.num_layers, args.dropout).to(device)
    learning_rate = args.learning_rate if args.learning_rate is not None else 0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    previous_steps = 0
    checkpoint_restored = False
    if checkpoint is not None:
        if checkpoint_matches_model(checkpoint, model):
            restore_checkpoint(checkpoint, model, optimizer)
            checkpoint_restored = True
            if args.learning_rate is not None:
                for parameter_group in optimizer.param_groups:
                    parameter_group["lr"] = args.learning_rate
            print(f"Restored training checkpoint from {checkpoint_path}.")
        else:
            print(
                f"Checkpoint {checkpoint_path} is incompatible with the current "
                "model architecture; starting with fresh model weights."
            )
    loss_function = nn.MSELoss()

    first_target_index = args.window_steps
    if checkpoint_restored:
        first_target_index = find_resume_target_index(
            timestamps,
            args.window_steps,
            checkpoint.get("last_trained_timestamp"),
            checkpoint.get("last_trained_index"),
        )
        if first_target_index > args.window_steps:
            print(
                f"Continuing from candle after "
                f"{checkpoint.get('last_trained_timestamp')}."
            )

    previous_steps = first_target_index - args.window_steps
    overall_steps = len(candles) - args.window_steps
    total_steps = len(candles) - first_target_index
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    recent_actual: deque[torch.Tensor] = deque(maxlen=args.report_every)
    recent_predictions: deque[torch.Tensor] = deque(maxlen=args.report_every)
    recent_losses: deque[torch.Tensor] = deque(maxlen=args.report_every)
    started_at = time.monotonic()

    print(f"Training on {device}; {len(candles):,} candles; {args.window_steps:,}-candle OHLCV window.")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(
        f"Performing {total_steps:,} target candles in batches of "
        f"{args.batch_size:,}; "
        f"overall position will be {previous_steps + total_steps:,}/{overall_steps:,}."
    )
    if total_steps == 0:
        print("No new candles are available for additional training.")
        print(f"Saved model checkpoint remains at {checkpoint_path}")
        return
    model.train()
    batch_number = 0
    processed_steps = 0
    end_target_index = first_target_index + total_steps
    for batch_start in range(first_target_index, end_target_index, args.batch_size):
        batch_target_indices = range(
            batch_start,
            min(batch_start + args.batch_size, end_target_index),
        )
        batch_inputs: list[torch.Tensor] = []
        batch_targets: list[torch.Tensor] = []
        batch_base_prices: list[torch.Tensor] = []
        batch_actual_indices: list[int] = []

        for target_index in batch_target_indices:
            window = candle_tensor[target_index - args.window_steps : target_index]
            normalized_window, base_price = normalize_candle_window_tensor(window)
            batch_inputs.append(normalized_window)
            batch_targets.append(
                candle_tensor[target_index, 0] / base_price - 1
            )
            batch_base_prices.append(base_price)
            batch_actual_indices.append(target_index)

        inputs = torch.stack(batch_inputs)
        target = torch.stack(batch_targets).view(-1, 1)
        base_prices = torch.stack(batch_base_prices)

        optimizer.zero_grad(set_to_none=True)
        prediction = model(inputs)
        loss = loss_function(prediction, target)
        loss.backward()
        optimizer.step()

        predicted_prices = (prediction.detach().view(-1) + 1) * base_prices
        for target_index, actual_prediction in zip(
            batch_actual_indices,
            predicted_prices,
        ):
            recent_actual.append(open_prices[target_index].detach())
            recent_predictions.append(actual_prediction)
        recent_losses.append(loss.detach())
        batch_number += 1
        processed_steps += len(batch_actual_indices)
        latest_target_index = batch_actual_indices[-1]

        if batch_number % args.report_every == 0 or processed_steps == total_steps:
            mean_loss = torch.stack(tuple(recent_losses)).mean().item()
            latest_actual = recent_actual[-1].item()
            latest_prediction = recent_predictions[-1].item()
            elapsed = time.monotonic() - started_at
            print(
                f"Step {previous_steps + processed_steps:,}/{overall_steps:,} overall | "
                f"mean MSE (scaled): {mean_loss:.8f} | "
                f"actual open: {latest_actual:.2f} | "
                f"predicted open: {latest_prediction:.2f} | "
                f"elapsed: {elapsed / 60:.1f} min"
            )
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                args,
                previous_steps + processed_steps,
                timestamps[latest_target_index] if timestamps else None,
                timestamps[-1] if timestamps else None,
                latest_target_index,
            )
            save_plot(plot_path, recent_actual, recent_predictions)
    print(f"Saved model checkpoint to {checkpoint_path}")
    print(f"Saved latest training plot to {plot_path}")


if __name__ == "__main__":
    main()

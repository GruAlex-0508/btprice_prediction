#!/usr/bin/env python3
"""Online one-step-ahead LSTM training over historical 5-minute BTC candles."""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from btc_lstm import BitcoinLSTM, DEFAULT_WINDOW_STEPS, load_open_prices


def save_checkpoint(
    path: Path,
    model: BitcoinLSTM,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    training_steps: int,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_steps": training_steps,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "window_steps": args.window_steps,
            "feature": "open price relative to the first open in the window",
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
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="training device (default: cuda; use cpu to explicitly opt out)",
    )
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--max-steps", type=int, help="optional limit for a short test run")
    args = parser.parse_args()
    if args.window_steps < 1 or args.hidden_size < 1 or args.num_layers < 1:
        parser.error("window steps, hidden size, and layer count must be positive")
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
        args.window_steps = int(checkpoint["window_steps"])

    prices = load_open_prices(args.data)
    if len(prices) <= args.window_steps:
        raise ValueError(
            f"Need more than {args.window_steps:,} candles; found {len(prices):,}"
        )

    price_tensor = torch.as_tensor(prices, device=device)
    model = BitcoinLSTM(args.hidden_size, args.num_layers, args.dropout).to(device)
    learning_rate = args.learning_rate if args.learning_rate is not None else 0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    previous_steps = 0
    if checkpoint is not None:
        if checkpoint_matches_model(checkpoint, model):
            previous_steps = restore_checkpoint(checkpoint, model, optimizer)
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

    total_steps = len(prices) - args.window_steps
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    recent_actual: deque[torch.Tensor] = deque(maxlen=args.report_every)
    recent_predictions: deque[torch.Tensor] = deque(maxlen=args.report_every)
    recent_losses: deque[torch.Tensor] = deque(maxlen=args.report_every)
    started_at = time.monotonic()

    print(f"Training on {device}; {len(prices):,} candles; {args.window_steps:,}-candle input window.")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Performing {total_steps:,} sequential updates.")
    model.train()
    for step, target_index in enumerate(
        range(args.window_steps, args.window_steps + total_steps), start=1
    ):
        window = price_tensor[target_index - args.window_steps : target_index]
        base_price = window[0]
        inputs = (window / base_price - 1).view(1, -1, 1)
        target = (price_tensor[target_index] / base_price - 1).view(1, 1)

        optimizer.zero_grad(set_to_none=True)
        prediction = model(inputs)
        loss = loss_function(prediction, target)
        loss.backward()
        optimizer.step()

        recent_actual.append(price_tensor[target_index].detach())
        recent_predictions.append((prediction.detach().reshape(()) + 1) * base_price)
        recent_losses.append(loss.detach())

        if step % args.report_every == 0 or step == total_steps:
            mean_loss = torch.stack(tuple(recent_losses)).mean().item()
            latest_actual = recent_actual[-1].item()
            latest_prediction = recent_predictions[-1].item()
            elapsed = time.monotonic() - started_at
            print(
                f"Step {step:,}/{total_steps:,} | "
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
                previous_steps + step,
            )
            save_plot(plot_path, recent_actual, recent_predictions)
    print(f"Saved model checkpoint to {checkpoint_path}")
    print(f"Saved latest training plot to {plot_path}")


if __name__ == "__main__":
    main()

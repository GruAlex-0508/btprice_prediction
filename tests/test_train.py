import argparse
import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train
from btc_lstm import (
    DEFAULT_WINDOW_STEPS,
    BitcoinLSTM,
    normalize_candle_window,
)


class TrainingCheckpointTests(unittest.TestCase):
    def test_default_window_covers_60_days_of_five_minute_candles(self):
        self.assertEqual(DEFAULT_WINDOW_STEPS, 17_280)

    def test_main_trains_from_timestamped_ohlcv_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "candles.csv"
            output_dir = Path(directory) / "artifacts"
            output_dir.mkdir()
            old_model = BitcoinLSTM(hidden_size=4, num_layers=1, dropout=0)
            old_optimizer = torch.optim.Adam(old_model.parameters(), lr=0.001)
            train.save_checkpoint(
                output_dir / "btc_lstm.pkl",
                old_model,
                old_optimizer,
                argparse.Namespace(
                    hidden_size=4,
                    num_layers=1,
                    dropout=0,
                    window_steps=1,
                ),
                0,
                "2026-01-01T00:10:00+00:00",
                "2026-01-01T00:20:00+00:00",
                2,
            )
            with data_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=("timestamp", "open", "high", "low", "close", "volume"),
                )
                writer.writeheader()
                for minute, price in ((0, 100), (5, 101), (10, 102), (15, 103), (20, 104)):
                    writer.writerow(
                        {
                            "timestamp": f"2026-01-01T00:{minute:02d}:00+00:00",
                            "open": price,
                            "high": price + 1,
                            "low": price - 1,
                            "close": price + 0.5,
                            "volume": 10,
                        }
                    )

            output = io.StringIO()
            with (
                patch(
                    "sys.argv",
                    [
                        "train.py",
                        "--data",
                        str(data_path),
                        "--output-dir",
                        str(output_dir),
                        "--hidden-size",
                        "4",
                        "--num-layers",
                        "1",
                        "--dropout",
                        "0",
                        "--device",
                        "cpu",
                        "--report-every",
                        "1",
                        "--batch-size",
                        "8",
                        "--max-steps",
                        "1",
                    ],
                ),
                patch("train.DEFAULT_WINDOW_STEPS", 2),
                contextlib.redirect_stdout(output),
            ):
                train.main()

            self.assertTrue((output_dir / "btc_lstm.pkl").is_file())
            self.assertIn("Continuing from candle after 2026-01-01T00:10:00+00:00.", output.getvalue())
            self.assertIn(
                "Step 2/3 overall |",
                output.getvalue(),
            )
            checkpoint = torch.load(
                output_dir / "btc_lstm.pkl", map_location="cpu", weights_only=True
            )
            self.assertEqual(checkpoint["window_steps"], 2)

    def test_candle_window_normalizes_all_five_features(self):
        window = torch.tensor(
            [
                [100, 105, 95, 102, 10],
                [102, 108, 100, 106, 30],
            ],
            dtype=torch.float32,
        ).numpy()

        normalized, base_price = normalize_candle_window(window)

        self.assertEqual(normalized.shape, (2, 5))
        self.assertEqual(base_price, 100)
        self.assertAlmostEqual(normalized[0, 0], 0.0)
        self.assertAlmostEqual(normalized[0, 1], 0.05)
        self.assertAlmostEqual(normalized[0, 2], -0.05)
        self.assertAlmostEqual(normalized[0, 3], 0.02)
        self.assertAlmostEqual(normalized[0, 4], -0.5)

    def test_device_selection_requires_cuda_when_requested(self):
        with patch("train.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                train.select_device("cuda")

    def test_device_selection_uses_requested_cuda_or_cpu(self):
        with patch("train.torch.cuda.is_available", return_value=True):
            self.assertEqual(train.select_device("cuda"), torch.device("cuda"))
        self.assertEqual(train.select_device("cpu"), torch.device("cpu"))

    def test_checkpoint_restores_model_optimizer_and_step_count(self):
        source_model = BitcoinLSTM(hidden_size=4, num_layers=1, dropout=0)
        source_optimizer = torch.optim.Adam(source_model.parameters(), lr=0.005)
        prediction = source_model(torch.ones(1, 3, 5))
        prediction.sum().backward()
        source_optimizer.step()
        args = argparse.Namespace(
            hidden_size=4,
            num_layers=1,
            dropout=0,
            window_steps=3,
        )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "checkpoint.pkl"
            train.save_checkpoint(
                checkpoint_path, source_model, source_optimizer, args, 12
            )
            checkpoint = torch.load(checkpoint_path, weights_only=True)

        restored_model = BitcoinLSTM(hidden_size=4, num_layers=1, dropout=0)
        restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=0.001)
        training_steps = train.restore_checkpoint(
            checkpoint, restored_model, restored_optimizer
        )

        self.assertEqual(training_steps, 12)
        for expected, actual in zip(
            source_model.parameters(), restored_model.parameters()
        ):
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(restored_optimizer.param_groups[0]["lr"], 0.005)
        self.assertTrue(restored_optimizer.state)

    def test_legacy_checkpoint_restores_weights_without_optimizer_state(self):
        source_model = BitcoinLSTM(hidden_size=4, num_layers=1, dropout=0)
        checkpoint = {"state_dict": source_model.state_dict()}
        restored_model = BitcoinLSTM(hidden_size=4, num_layers=1, dropout=0)
        optimizer = torch.optim.Adam(restored_model.parameters(), lr=0.001)

        training_steps = train.restore_checkpoint(checkpoint, restored_model, optimizer)

        self.assertEqual(training_steps, 0)
        self.assertFalse(optimizer.state)
        for expected, actual in zip(
            source_model.parameters(), restored_model.parameters()
        ):
            self.assertTrue(torch.equal(expected, actual))

    def test_incompatible_checkpoint_architecture_is_detected(self):
        model = BitcoinLSTM(hidden_size=4, num_layers=1, dropout=0)

        self.assertFalse(train.checkpoint_matches_model({"state_dict": {}}, model))

    def test_resume_starts_after_last_trained_candle(self):
        timestamps = [f"2026-01-01T00:{minute:02d}:00+00:00" for minute in range(5)]

        start_index = train.find_resume_target_index(
            timestamps,
            window_steps=2,
            last_trained_timestamp=timestamps[3],
        )

        self.assertEqual(start_index, 4)

    def test_resume_with_missing_timestamp_restarts_from_initial_window(self):
        timestamps = ["2026-01-01T00:00:00+00:00"]

        start_index = train.find_resume_target_index(
            timestamps,
            window_steps=288,
            last_trained_timestamp="2025-01-01T00:00:00+00:00",
        )

        self.assertEqual(start_index, 288)

    def test_resume_prefers_matching_explicit_checkpoint_index(self):
        timestamps = [f"2026-01-01T00:{minute:02d}:00+00:00" for minute in range(5)]

        start_index = train.find_resume_target_index(
            timestamps,
            window_steps=2,
            last_trained_timestamp=timestamps[3],
            last_trained_index=3,
        )

        self.assertEqual(start_index, 4)

    def test_resume_rejects_stale_explicit_checkpoint_index(self):
        timestamps = [f"2026-01-01T00:{minute:02d}:00+00:00" for minute in range(5)]

        start_index = train.find_resume_target_index(
            timestamps,
            window_steps=2,
            last_trained_timestamp=timestamps[3],
            last_trained_index=1,
        )

        self.assertEqual(start_index, 4)


if __name__ == "__main__":
    unittest.main()

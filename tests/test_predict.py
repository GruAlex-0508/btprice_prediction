import contextlib
import io
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch

import predict
from btc_lstm import INTERVAL_SECONDS


class PredictionTests(unittest.TestCase):
    def test_prediction_range_contains_60_days_of_aligned_candles(self):
        now = datetime(2025, 1, 3, 12, 7, 42, tzinfo=timezone.utc)

        start_ms, end_ms = predict.prediction_range(now)

        interval_ms = INTERVAL_SECONDS * 1000
        self.assertEqual(start_ms % interval_ms, 0)
        self.assertEqual(end_ms % interval_ms, 0)
        self.assertEqual((end_ms - start_ms) // interval_ms + 1, 60 * 24 * 12)
        self.assertLessEqual(end_ms, int((now.timestamp() - INTERVAL_SECONDS) * 1000))

    def test_main_fetches_history_and_compares_prediction_with_live_price(self):
        class ConstantModel:
            def __init__(self, **kwargs):
                self.configuration = kwargs

            def to(self, device):
                self.device = device
                return self

            def load_state_dict(self, state_dict):
                self.state_dict = state_dict

            def eval(self):
                pass

            def __call__(self, inputs):
                return torch.tensor([[0.1]], device=inputs.device)

        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "recent.csv"
            candles = [[300_000, "100", "110", "90", "105", "1"]]
            checkpoint = {
                "window_steps": 1,
                "hidden_size": 1,
                "num_layers": 1,
                "dropout": 0.0,
                "state_dict": {},
            }
            output = io.StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    ["predict.py", "--data", str(data_path), "--checkpoint", "model.pkl"],
                ),
                patch("predict.torch.cuda.is_available", return_value=False),
                patch("predict.torch.load", return_value=checkpoint),
                patch("predict.DEFAULT_WINDOW_STEPS", 1),
                patch("predict.prediction_range", return_value=(300_000, 300_000)),
                patch("predict.fetch_data.download_candles", return_value=candles) as download,
                patch("predict.fetch_data.request_ticker_price", return_value=120.0),
                patch("predict.BitcoinLSTM", ConstantModel),
                contextlib.redirect_stdout(output),
            ):
                predict.main()

            download.assert_called_once_with(300_000, 300_000)
            self.assertTrue(data_path.is_file())
            self.assertIn(
                "Predicted BTCUSDT next 5-minute open: 110.00 USDT",
                output.getvalue(),
            )
            self.assertIn("Real BTCUSDT price: 120.00 USDT", output.getvalue())
            self.assertIn("Absolute error: 10.00 USDT (8.3333%)", output.getvalue())


if __name__ == "__main__":
    unittest.main()

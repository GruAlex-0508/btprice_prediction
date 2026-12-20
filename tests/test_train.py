import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train
from btc_lstm import BitcoinLSTM


class TrainingCheckpointTests(unittest.TestCase):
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
        prediction = source_model(torch.ones(1, 3, 1))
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


if __name__ == "__main__":
    unittest.main()

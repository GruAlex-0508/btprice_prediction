import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fetch_data


class DownloadCandlesTests(unittest.TestCase):
    def test_datetime_requires_valid_timezone_aware_iso8601(self):
        parsed = fetch_data.parse_datetime("2021-01-01T00:00:00Z")
        self.assertEqual(parsed.isoformat(), "2021-01-01T00:00:00+00:00")
        with self.assertRaisesRegex(fetch_data.argparse.ArgumentTypeError, "timezone"):
            fetch_data.parse_datetime("2021-01-01")
        with self.assertRaisesRegex(fetch_data.argparse.ArgumentTypeError, "invalid ISO 8601"):
            fetch_data.parse_datetime("not-a-date")

    @patch("fetch_data.request_klines")
    def test_paginates_until_requested_range_is_complete(self, request_klines):
        first = [[0], [fetch_data.INTERVAL_MS]]
        second = [[2 * fetch_data.INTERVAL_MS]]
        request_klines.side_effect = [first, second]

        candles = fetch_data.download_candles(0, 3 * fetch_data.INTERVAL_MS - 1)

        self.assertEqual(candles, first + second)
        self.assertEqual(
            request_klines.call_args_list,
            [
                unittest.mock.call(0, 3 * fetch_data.INTERVAL_MS - 1),
                unittest.mock.call(2 * fetch_data.INTERVAL_MS, 3 * fetch_data.INTERVAL_MS - 1),
            ],
        )

    @patch("fetch_data.request_klines", return_value=[])
    def test_empty_range_is_reported(self, request_klines):
        with self.assertRaisesRegex(RuntimeError, "no candles"):
            fetch_data.download_candles(0, fetch_data.INTERVAL_MS)

    @patch("fetch_data.urllib.request.urlopen")
    def test_request_ticker_price_returns_valid_btcusdt_price(self, urlopen):
        response = unittest.mock.MagicMock()
        response.__enter__.return_value = response
        urlopen.return_value = response
        with patch("fetch_data.json.load", return_value={"symbol": "BTCUSDT", "price": "65000.25"}):
            price = fetch_data.request_ticker_price()

        self.assertEqual(price, 65000.25)
        urlopen.assert_called_once()

    @patch("fetch_data.urllib.request.urlopen")
    def test_request_ticker_price_rejects_invalid_response(self, urlopen):
        response = unittest.mock.MagicMock()
        response.__enter__.return_value = response
        urlopen.return_value = response
        with patch("fetch_data.json.load", return_value={"symbol": "BTCUSDT", "price": "nan"}):
            with self.assertRaisesRegex(RuntimeError, "Invalid Binance ticker price"):
                fetch_data.request_ticker_price()

    def test_missing_exchange_intervals_are_filled_from_previous_close(self):
        first_timestamp = 1679661000000
        candles = [
            [first_timestamp, "28080", "28080", "28080", "28080", "0"],
            [first_timestamp + fetch_data.INTERVAL_MS, "28080", "28080", "28080", "28080", "0"],
            [first_timestamp + 17 * fetch_data.INTERVAL_MS, "28079.99", "28079.99", "27835", "27858.24", "1"],
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candles.csv"

            filled_count = fetch_data.write_candles(output, candles)

            with output.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))
        self.assertEqual(filled_count, 15)
        self.assertEqual(len(rows), 18)
        self.assertEqual(rows[2]["timestamp"], "2023-03-24T12:40:00+00:00")
        self.assertEqual(
            (rows[2]["open"], rows[2]["high"], rows[2]["low"], rows[2]["close"], rows[2]["volume"]),
            ("28080", "28080", "28080", "28080", "0"),
        )
        self.assertEqual(rows[-1]["timestamp"], "2023-03-24T13:55:00+00:00")

    def test_invalid_data_does_not_replace_existing_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candles.csv"
            output.write_text("existing data\n", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "unaligned"):
                fetch_data.write_candles(output, [[1, "1", "1", "1", "1", "1"]])

            self.assertEqual(output.read_text(encoding="utf-8"), "existing data\n")
            self.assertEqual(list(Path(directory).iterdir()), [output])

    @patch("fetch_data.download_candles")
    def test_existing_csv_resumes_after_last_saved_candle(self, download_candles):
        first_timestamp = 1679661000000
        initial_candles = [
            [first_timestamp, "28080", "28080", "28080", "28080", "0"],
            [first_timestamp + fetch_data.INTERVAL_MS, "28080", "28080", "28080", "28080", "0"],
        ]
        next_timestamp = first_timestamp + 17 * fetch_data.INTERVAL_MS
        download_candles.return_value = [
            [next_timestamp, "28079.99", "28079.99", "27835", "27858.24", "1"]
        ]

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candles.csv"
            fetch_data.write_candles(output, initial_candles)
            with patch.object(sys, "argv", ["fetch_data.py", "--output", str(output)]):
                fetch_data.main()

            download_candles.assert_called_once()
            self.assertEqual(
                download_candles.call_args.args[0],
                first_timestamp + 2 * fetch_data.INTERVAL_MS,
            )
            with output.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))
        self.assertEqual(len(rows), 18)
        self.assertEqual(rows[-1]["timestamp"], "2023-03-24T13:55:00+00:00")


if __name__ == "__main__":
    unittest.main()

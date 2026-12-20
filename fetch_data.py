#!/usr/bin/env python3
"""Download historical 5-minute BTCUSDT candles from Binance into a CSV."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Iterator

INTERVAL_MS = 5 * 60 * 1000
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
BINANCE_TICKER_PRICE_URL = "https://api.binance.com/api/v3/ticker/price"
CSV_FIELDS = ("timestamp", "open", "high", "low", "close", "volume")


def parse_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid ISO 8601 date/time: {value}") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("date/time must include a timezone, e.g. +00:00 or Z")
    return parsed.astimezone(timezone.utc)


def request_klines(start_ms: int, end_ms: int) -> list[list[object]]:
    params = urllib.parse.urlencode(
        {
            "symbol": "BTCUSDT",
            "interval": "5m",
            "limit": 1000,
            "startTime": start_ms,
            "endTime": end_ms,
        }
    )
    request = urllib.request.Request(
        f"{BINANCE_KLINES_URL}?{params}",
        headers={"User-Agent": "btc-lstm-historical-data/1.0"},
    )

    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.load(response)
            if not isinstance(payload, list):
                raise RuntimeError(f"Unexpected Binance API response: {payload}")
            return payload
        except urllib.error.HTTPError as error:
            if error.code not in (418, 429) and error.code < 500:
                raise
            if attempt == 5:
                raise
            retry_after = error.headers.get("Retry-After")
            delay = float(retry_after) if retry_after else min(2**attempt, 60)
            time.sleep(delay)
        except urllib.error.URLError:
            if attempt == 5:
                raise
            time.sleep(min(2**attempt, 60))

    raise RuntimeError("Binance request retry limit reached")


def request_ticker_price() -> float:
    params = urllib.parse.urlencode({"symbol": "BTCUSDT"})
    request = urllib.request.Request(
        f"{BINANCE_TICKER_PRICE_URL}?{params}",
        headers={"User-Agent": "btc-lstm-historical-data/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if not isinstance(payload, dict) or payload.get("symbol") != "BTCUSDT":
        raise RuntimeError(f"Unexpected Binance ticker response: {payload}")
    try:
        price = float(payload["price"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Invalid Binance ticker price: {payload}") from error
    if not math.isfinite(price) or price <= 0:
        raise RuntimeError(f"Invalid Binance ticker price: {payload}")
    return price


def download_candles(start_ms: int, end_ms: int) -> list[list[object]]:
    candles: list[list[object]] = []
    cursor = start_ms
    while cursor <= end_ms:
        page = request_klines(cursor, end_ms)
        if not page:
            break
        candles.extend(page)
        next_cursor = int(page[-1][0]) + INTERVAL_MS
        if next_cursor <= cursor:
            raise RuntimeError("Binance returned candles without advancing the time cursor")
        cursor = next_cursor
        print(f"\rFetched {len(candles):,} candles...", end="", flush=True)
    print()
    if not candles:
        raise RuntimeError("Binance returned no candles for the requested date range")
    return candles


def read_existing_candles(path: Path) -> Iterator[list[object]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or not set(CSV_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain these columns: {', '.join(CSV_FIELDS)}")
        for row_number, row in enumerate(reader, start=2):
            try:
                timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid timestamp on CSV row {row_number}") from error
            if timestamp.tzinfo is None:
                raise ValueError(f"CSV timestamp on row {row_number} must include a timezone")
            timestamp_ms = int(timestamp.timestamp() * 1000)
            if timestamp.microsecond or timestamp_ms % INTERVAL_MS:
                raise ValueError(f"CSV timestamp on row {row_number} is not aligned to a 5-minute interval")
            yield [
                timestamp_ms,
                row["open"],
                row["high"],
                row["low"],
                row["close"],
                row["volume"],
            ]


def inspect_existing_candles(path: Path) -> tuple[int, int]:
    latest_timestamp: int | None = None
    count = 0
    for candle in read_existing_candles(path):
        timestamp = int(candle[0])
        if latest_timestamp is not None and timestamp <= latest_timestamp:
            raise ValueError(f"{path} contains duplicate or out-of-order candles")
        latest_timestamp = timestamp
        count += 1
    if latest_timestamp is None:
        raise ValueError(f"{path} contains no candle rows")
    return latest_timestamp, count


def write_candles(output: Path, candles: Iterable[list[object]]) -> int:
    """Write a continuous 5-minute CSV, forward-filling intervals absent from Binance."""
    temporary_path: Path | None = None
    filled_count = 0
    previous_timestamp: int | None = None
    previous_close: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            prefix=f".{output.name}.",
            suffix=".tmp",
            dir=output.parent,
            delete=False,
        ) as csv_file:
            temporary_path = Path(csv_file.name)
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for candle in candles:
                timestamp = int(candle[0])
                if timestamp % INTERVAL_MS:
                    raise RuntimeError(f"Binance returned an unaligned candle timestamp: {timestamp}")
                if previous_timestamp is not None:
                    if timestamp <= previous_timestamp:
                        raise RuntimeError("Binance returned duplicate or out-of-order candles")
                    missing_timestamp = previous_timestamp + INTERVAL_MS
                    while missing_timestamp < timestamp:
                        if previous_close is None:
                            raise RuntimeError("Cannot fill a missing candle without a previous close price")
                        writer.writerow(
                            {
                                "timestamp": datetime.fromtimestamp(
                                    missing_timestamp / 1000, timezone.utc
                                ).isoformat(),
                                "open": previous_close,
                                "high": previous_close,
                                "low": previous_close,
                                "close": previous_close,
                                "volume": "0",
                            }
                        )
                        filled_count += 1
                        missing_timestamp += INTERVAL_MS
                writer.writerow(
                    {
                        "timestamp": datetime.fromtimestamp(timestamp / 1000, timezone.utc).isoformat(),
                        "open": candle[1],
                        "high": candle[2],
                        "low": candle[3],
                        "close": candle[4],
                        "volume": candle[5],
                    }
                )
                previous_timestamp = timestamp
                previous_close = str(candle[4])
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return filled_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years",
        type=float,
        default=5,
        help="history length for a new download or --fresh rebuild (default: 5)",
    )
    parser.add_argument(
        "--start",
        type=parse_datetime,
        help="start a new download at this UTC date, e.g. 2021-01-01T00:00:00Z",
    )
    parser.add_argument("--end", type=parse_datetime, help="UTC end date (defaults to the latest closed candle)")
    parser.add_argument("--output", type=Path, default=Path("data/BTCUSDT_5m.csv"))
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="ignore an existing output file and download history from scratch",
    )
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    resuming = args.output.is_file() and not args.fresh and args.start is None
    if resuming:
        last_timestamp, existing_count = inspect_existing_candles(args.output)
        start_ms = last_timestamp + INTERVAL_MS
        print(
            f"Resuming {args.output} after "
            f"{datetime.fromtimestamp(last_timestamp / 1000, timezone.utc).isoformat()} "
            f"({existing_count:,} saved candles)."
        )
    else:
        start = args.start or now - timedelta(days=365 * args.years)
        start_ms = int(start.timestamp() * 1000)
        start_ms -= start_ms % INTERVAL_MS
        existing_count = 0
    if args.end:
        end_ms = int(args.end.timestamp() * 1000)
    else:
        current_candle_start = int(now.timestamp() * 1000)
        current_candle_start -= current_candle_start % INTERVAL_MS
        end_ms = current_candle_start - 1
    if start_ms > end_ms:
        if resuming:
            print(f"{args.output} is already up to date.")
            return
        parser.error("start must be earlier than end")

    candles = download_candles(start_ms, end_ms)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if resuming:
        filled_count = write_candles(
            args.output,
            itertools.chain(read_existing_candles(args.output), candles),
        )
    else:
        filled_count = write_candles(args.output, candles)
    print(
        f"Saved {existing_count + len(candles) + filled_count:,} candles to {args.output} "
        f"({filled_count:,} empty intervals filled with the previous close)"
    )


if __name__ == "__main__":
    main()

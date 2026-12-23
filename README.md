# BTC 5-minute LSTM

Downloads BTCUSDT 5-minute candles from Binance, trains an online one-step-ahead
LSTM using each candle's **open, high, low, close, and volume** features, and
predicts the next 5-minute open.
The model input is the previous 60 days (17,280 candles) by default. Each
training prediction is compared with the following candle's actual open, then
the model is updated before moving on by one candle.

## Setup

Create/activate a virtual environment and install `requirements.txt`. For GPU
training, install a CUDA-enabled PyTorch build compatible with your NVIDIA
driver and GT 1030 before installing the remaining requirements. The scripts
select CUDA when PyTorch reports it is available and otherwise use CPU; check
the training startup output to confirm which device is selected.

## Download data

```bash
python fetch_data.py
```

For a new output file, this saves five years of candles to
`data/BTCUSDT_5m.csv`. If that file already exists, the fetcher automatically
continues after its last saved candle instead of downloading the history again.
Missing exchange intervals are filled using the previous close and zero volume.
The public Binance API is paginated automatically. You can change the output
or date range, for example:

```bash
python fetch_data.py --start 2021-01-01T00:00:00Z --output data/btc.csv
```

Use `--fresh` to rebuild the default output with five years of history, or
combine `--fresh` with `--start` to rebuild from a specific date.

## Train

The project environment uses PyTorch `2.14.1+cu126` to match this machine's
CUDA 12.6 driver. To recreate that GPU setup:

```bash
.venv/bin/python -m pip install --force-reinstall "torch==2.14.1+cu126" \
  --index-url https://download.pytorch.org/whl/cu126
```

Train on the GPU with:

```bash
.venv/bin/python train.py --data data/BTCUSDT_5m.csv --device cuda
```

The trainer walks forward chronologically, makes minibatched updates after
the initial two-month (17,280-candle) OHLCV window, and prints status every 100
updates. The default batch size is 1; use `--batch-size` to change it. Progress
reports show the overall position in the dataset. Every
reporting interval it overwrites `artifacts/btc_lstm.pkl` with the latest
checkpoint and `artifacts/training_progress.png` with a plot of the most recent
actual and predicted opens. If that checkpoint exists, the next run restores
its model and optimizer state before making another pass over the CSV. Existing
checkpoints that contain only model weights are also supported; their optimizer
starts fresh for the first resumed run. A five-year run involves roughly half
a million sequential updates and can take a long time, especially on a GT 1030.
Use `--max-steps 200` for a short test run.

After the checkpoint has been trained on timestamped data, later runs start from
the first candle after the checkpoint's last trained timestamp rather than
replaying the entire CSV. Use `--fresh` data or replace the CSV with data that
does not contain the checkpoint timestamp to start a full pass.
The default training window is always 60 days, even when resuming an older
checkpoint that used a shorter window. Prediction requires a checkpoint trained
with this 60-day window.
Training uses CUDA by default and stops with an error if CUDA is unavailable;
the NVIDIA driver must be compatible with the installed CUDA-enabled PyTorch
build. Pass `--device cpu` to explicitly train on the CPU.

## Predict

Fetch the latest 60 days of 5-minute candles and compare the model's prediction
with Binance's live BTCUSDT ticker price:

```bash
python predict.py
```

The fetched candles, ending with the latest candle whose open is at or before
five minutes ago, are saved to `data/BTCUSDT_recent_5m.csv` by default. Use
`--data` to select a different output path. The checkpoint is loaded from
`artifacts/btc_lstm.pkl` by default. The script prints the predicted next
5-minute open, live ticker price, and absolute and percentage error.

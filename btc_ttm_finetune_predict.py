#!/usr/bin/env python3
"""
BTC price prediction using IBM Granite TTM (Tiny Time Mixers).
Finetunes the pre-trained TTM on btc_hourly_ohclv_ta.csv and runs evaluation + prediction.

Google Colab: Upload this file + btc_hourly_ohclv_ta.csv to /content.
  Cell 1:  %run btc_ttm_finetune_predict.py
  (Script runs setup_colab() then main(). First run installs deps; if you see import errors,
   use Runtime > Restart session, then run Cell 1 again.)
  Import alternative: sys.path.insert(0, "/content"); from btc_ttm_finetune_predict import setup_colab, main; setup_colab(); main()
"""

import os
import sys
import argparse
import subprocess

# Detect Colab
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

import numpy as np
import pandas as pd
import torch
from transformers import Trainer, TrainingArguments, set_seed
from tsfm_public import TimeSeriesPreprocessor, get_datasets, get_model

# --- Colab config: edit these when running in Google Colab ---
COLAB_CONFIG = {
    "data_path": "btc_hourly_ohclv_ta.csv",       # or "/content/drive/MyDrive/.../btc_hourly_ohclv_ta.csv"
    "out_dir": "btc_ttm_output",                  # or "/content/drive/MyDrive/.../btc_ttm_output"
    "epochs": 5,
    "batch_size": 32,
    "lr": 1e-4,
    "no_train": False,
    "use_drive": True,                            # mount Google Drive and use paths above
}

# Default paths (used when not in Colab or when config not used)
DEFAULT_CSV = "btc_hourly_ohclv_ta.csv"
DEFAULT_OUT_DIR = "btc_ttm_output"
SEED = 42

# Forecasting setup (hourly data: 512h context ~21 days, 96h forecast ~4 days)
CONTEXT_LENGTH = 512
PREDICTION_LENGTH = 96
TTM_MODEL_PATH = "ibm-granite/granite-timeseries-ttm-r2"


def setup_colab(use_drive=None, install_deps=True):
    """
    Run once in Colab before training.
    - Fixes broken ~orch and torch/transformers conflicts, then installs a compatible stack.
    - Optionally mounts Google Drive at /content/drive/MyDrive.
    """
    if not IN_COLAB:
        return
    if install_deps:
        # Colab has pre-installed torch 2.10 + torchaudio/torchvision; our stack wants torch<2.9 and transformers 4.56.
        # Do a clean install so transformers can import PreTrainedModel correctly.
        pip = [sys.executable, "-m", "pip"]
        # Remove invalid/corrupt dist (often left as ~orch)
        for bad in ("~orch", "~ensors", "~orchvision", "~orchaudio"):
            subprocess.run(pip + ["uninstall", "-y", bad], capture_output=True)
        # Uninstall so we can reinstall a consistent set (avoids partial mix)
        for pkg in ("torchaudio", "torchvision", "transformers", "granite-tsfm", "torch"):
            subprocess.run(pip + ["uninstall", "-y", pkg], capture_output=True)
        # Install in order: torch (no torchvision/torchaudio to avoid pulling torch 2.10), then transformers, then granite-tsfm
        subprocess.run(pip + ["install", "-q", "torch>=2.0.0,<2.9"], check=True)
        subprocess.run(pip + ["install", "-q", "transformers[torch]==4.56.0"], check=True)
        subprocess.run(pip + ["install", "-q", "granite-tsfm"], check=True)
        subprocess.run(pip + ["install", "-q", "pandas", "scikit-learn", "datasets", "matplotlib", "numpy", "filelock"], check=True)
        print("Dependencies installed (Colab stack).")
    if use_drive if use_drive is not None else COLAB_CONFIG.get("use_drive", False):
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        print("Drive mounted at /content/drive/MyDrive.")


def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """Load BTC OHLCV+TA CSV and prepare datetime; drop rows with NaN in used columns."""
    df = pd.read_csv(csv_path)
    df["DATETIME"] = pd.to_datetime(df["DATETIME"], utc=False)
    # Use columns that we need for target + conditional; drop rows with NaN in any of them
    use_cols = [
        "DATETIME", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME",
        "SMA_20", "RSI", "MACD", "MACD_SIGNAL", "EMA_12",
    ]
    available = [c for c in use_cols if c in df.columns]
    df = df[available].dropna(axis=0, how="any")
    return df


def get_column_specifiers():
    """Column config: predict CLOSE; use others as conditional (past-only) features."""
    return {
        "timestamp_column": "DATETIME",
        "id_columns": [],
        "target_columns": ["CLOSE"],
        "conditional_columns": [
            "OPEN", "HIGH", "LOW", "VOLUME",
            "SMA_20", "EMA_12", "RSI", "MACD", "MACD_SIGNAL",
        ],
    }


def build_preprocessor(data: pd.DataFrame, column_specifiers: dict):
    """Build and train TimeSeriesPreprocessor on the full dataset."""
    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=CONTEXT_LENGTH,
        prediction_length=PREDICTION_LENGTH,
        scaling=True,
        encode_categorical=False,
        scaler_type="standard",
    )
    tsp.train(data)
    return tsp


def get_split_params():
    """Train / valid / test by fraction of timeline."""
    return {
        "train": [0.0, 0.6],
        "valid": [0.6, 0.8],
        "test": [0.8, 1.0],
    }


def load_ttm_for_finetune(tsp: TimeSeriesPreprocessor):
    """Load TTM with channel-mixing decoder for finetuning (backbone will be frozen)."""
    model = get_model(
        TTM_MODEL_PATH,
        context_length=CONTEXT_LENGTH,
        prediction_length=PREDICTION_LENGTH,
        prediction_channel_indices=tsp.prediction_channel_indices,
        num_input_channels=tsp.num_input_channels,
        exogenous_channel_indices=tsp.exogenous_channel_indices,
        decoder_mode="mix_channel",
    )
    # Freeze backbone to keep pretrained knowledge
    for param in model.backbone.parameters():
        param.requires_grad = False
    return model


def main(
    data_path=None,
    out_dir=None,
    epochs=None,
    batch_size=None,
    lr=None,
    no_train=None,
    **_
):
    """Run finetuning and evaluation. In Colab, pass no args to use COLAB_CONFIG."""
    # Resolve args: explicit kwargs > COLAB_CONFIG (if in Colab) > argparse > defaults
    if IN_COLAB:
        cfg = COLAB_CONFIG
        data_path = data_path if data_path is not None else cfg.get("data_path", DEFAULT_CSV)
        out_dir = out_dir if out_dir is not None else cfg.get("out_dir", DEFAULT_OUT_DIR)
        epochs = epochs if epochs is not None else cfg.get("epochs", 5)
        batch_size = batch_size if batch_size is not None else cfg.get("batch_size", 32)
        lr = lr if lr is not None else cfg.get("lr", 1e-4)
        no_train = no_train if no_train is not None else cfg.get("no_train", False)
    else:
        parser = argparse.ArgumentParser(description="Finetune IBM TTM on BTC and predict.")
        parser.add_argument("--data", type=str, default=DEFAULT_CSV, help="Path to btc_hourly_ohclv_ta.csv")
        parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR, help="Output and checkpoint directory")
        parser.add_argument("--epochs", type=int, default=5, help="Finetuning epochs")
        parser.add_argument("--batch-size", type=int, default=32, help="Per-device train batch size")
        parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate")
        parser.add_argument("--no-train", action="store_true", help="Skip finetuning, only run zeroshot eval and predict")
        args = parser.parse_args()
        data_path = data_path or args.data
        out_dir = out_dir or args.out_dir
        epochs = args.epochs if epochs is None else epochs
        batch_size = args.batch_size if batch_size is None else batch_size
        lr = args.lr if lr is None else lr
        no_train = getattr(args, "no_train", False) if no_train is None else no_train

    set_seed(SEED)
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    print("Loading data...")
    data = load_and_prepare_data(data_path)
    print(f"Rows after dropna: {len(data)}")

    column_specifiers = get_column_specifiers()
    # Ensure we only use columns present in data
    column_specifiers["target_columns"] = [c for c in column_specifiers["target_columns"] if c in data.columns]
    column_specifiers["conditional_columns"] = [
        c for c in column_specifiers["conditional_columns"] if c in data.columns
    ]

    # Preprocessor and splits
    tsp = build_preprocessor(data, column_specifiers)
    split_params = get_split_params()
    train_ds, valid_ds, test_ds = get_datasets(tsp, data, split_params)
    print(f"Train samples: {len(train_ds)}, Valid: {len(valid_ds)}, Test: {len(test_ds)}")

    # Load model for finetuning (channel-mix, backbone frozen)
    print("Loading TTM for finetuning...")
    model = load_ttm_for_finetune(tsp)

    # Use GPU in Colab if available
    fp16 = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        fp16=fp16,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
    )

    if not no_train:
        print("Finetuning...")
        trainer.train()
        trainer.save_model(os.path.join(out_dir, "btc_ttm_finetuned"))

    # Evaluate on test
    print("Evaluating on test set...")
    metrics = trainer.evaluate(test_ds)
    print("Test metrics:", metrics)

    # Predict on last context window and save a small prediction CSV
    model.eval()
    device = next(model.parameters()).device
    sample = test_ds[len(test_ds) - 1]
    past = sample["past_values"].unsqueeze(0).to(device)
    past_observed = sample["past_observed_mask"].unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(
            past_values=past,
            past_observed_mask=past_observed,
        )
    preds = outputs.prediction_outputs.cpu().numpy().squeeze()

    # Inverse transform predictions (CLOSE is first target channel)
    close_idx = 0
    id_key = list(tsp.target_scaler_dict.keys())[0]  # e.g. "0" for single series
    scaler = tsp.target_scaler_dict[id_key]
    preds_scaled = np.zeros((len(preds), len(column_specifiers["target_columns"])))
    preds_scaled[:, close_idx] = preds
    preds_original = scaler.inverse_transform(preds_scaled)[:, close_idx]

    out_df = pd.DataFrame({
        "horizon_step": np.arange(1, len(preds_original) + 1),
        "predicted_close": preds_original,
    })
    pred_path = os.path.join(out_dir, "predictions_sample.csv")
    out_df.to_csv(pred_path, index=False)
    print(f"Sample predictions saved to {pred_path}")

    return metrics


if __name__ == "__main__":
    if IN_COLAB:
        setup_colab()
    main()

#!/usr/bin/env python3
"""
train.py — Train a BioClinicalBERT multilabel classifier.

This script trains the NCAS Hospital Indication Classifier on a labelled CSV
dataset of antimicrobial prescription indications.  Training uses:
  - Bio_ClinicalBERT encoder (emilyalsentzer/Bio_ClinicalBERT)
  - Mean-pooling + linear classification head + sigmoid
  - Inverse-frequency class weighting
  - Per-label threshold optimisation on a held-out validation split
  - At-least-one-label fallback guarantee at inference time

The saved checkpoint embeds label names and per-label thresholds so it can
be loaded directly by the desktop application without any extra configuration.

Data format
-----------
See data/README.md for the expected CSV column layout.

Usage
-----
    python training/train.py \
        --train data/train.csv \
        --output model.pt \
        [--val    data/val.csv]       # optional held-out val; else 20% split \
        [--epochs 20]
        [--lr     1e-5]
        [--batch  8]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

# Resolve package root so the script works from the repo root or this directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ncas_indication.model import (
    BASE_MODEL_NAME,
    ClinicalBERTClassifier,
    ClinicalTextDataset,
    calculate_class_weights,
    find_optimal_thresholds,
)

try:
    from transformers import AutoTokenizer
except ImportError as e:
    sys.exit(f"Missing dependency: {e}\nRun: pip install -r requirements.txt")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NON_LABEL_COLS = {"row_number", "antimicrobial_indication", "null"}
VAL_SPLIT = 0.20      # fraction held out for threshold tuning when --val is absent
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "antimicrobial_indication" not in df.columns:
        sys.exit(
            f"Column 'antimicrobial_indication' not found in {path}.\n"
            "See data/README.md for the expected format."
        )
    return df


def get_label_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_LABEL_COLS]


def make_loader(texts, labels, tokenizer, batch_size, shuffle):
    ds = ClinicalTextDataset(texts, labels, tokenizer)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    train_file: str,
    output_path: str,
    val_file: str | None,
    num_epochs: int,
    lr: float,
    batch_size: int,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")
    print(f"Model  : {BASE_MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    train_df = load_csv(train_file)

    # Drop null / unannotatable rows if a 'null' column is present
    if "null" in train_df.columns:
        before = len(train_df)
        train_df = train_df[train_df["null"] == 0].copy()
        print(f"Dropped {before - len(train_df)} null rows → {len(train_df)} training samples")

    label_columns = get_label_columns(train_df)
    print(f"Labels ({len(label_columns)}): {label_columns}\n")

    if val_file:
        val_df = load_csv(val_file)
        val_df = val_df[val_df["null"] == 0].copy() if "null" in val_df.columns else val_df
    else:
        # Random 80/20 split
        train_df = train_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        split = int(len(train_df) * (1 - VAL_SPLIT))
        val_df = train_df.iloc[split:].reset_index(drop=True)
        train_df = train_df.iloc[:split].reset_index(drop=True)

    train_texts  = train_df["antimicrobial_indication"].tolist()
    val_texts    = val_df["antimicrobial_indication"].tolist()
    train_labels = train_df[label_columns].values.tolist()
    val_labels   = val_df[label_columns].values.tolist()

    print(f"Train : {len(train_texts)} samples")
    print(f"Val   : {len(val_texts)} samples\n")

    # Class distribution
    print("Label distribution (training set):")
    for col in label_columns:
        n = int(train_df[col].sum())
        print(f"  {col:<45} {n:>4}  ({n / len(train_df) * 100:.1f}%)")

    # ------------------------------------------------------------------
    # Dataloaders, model, optimiser, loss
    # ------------------------------------------------------------------
    class_weights = calculate_class_weights(train_labels).to(device)
    train_loader = make_loader(train_texts, train_labels, tokenizer, batch_size, shuffle=True)
    val_loader   = make_loader(val_texts,   val_labels,   tokenizer, batch_size, shuffle=False)

    model = ClinicalBERTClassifier(n_labels=len(label_columns)).to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    criterion = nn.BCELoss(weight=class_weights)

    # ------------------------------------------------------------------
    # Epoch loop
    # ------------------------------------------------------------------
    print(f"\nTraining for {num_epochs} epochs …\n")
    best_val_f1 = 0.0
    best_state: dict | None = None
    best_thresholds: list[float] = [0.5] * len(label_columns)

    for epoch in range(1, num_epochs + 1):
        # --- train ---
        model.train()
        epoch_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False):
            input_ids     = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(input_ids, attention_mask), labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # --- validate ---
        from sklearn.metrics import f1_score

        thresholds = find_optimal_thresholds(model, val_loader, device, len(label_columns))

        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                probs = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                for prob_row in probs.cpu().numpy():
                    preds = [1 if p > t else 0 for p, t in zip(prob_row, thresholds)]
                    all_preds.append(preds)
                all_true.extend(batch["labels"].numpy())

        val_f1 = f1_score(np.array(all_true), np.array(all_preds), average="weighted", zero_division=0)
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch:>3}  train_loss={avg_loss:.4f}  val_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_thresholds = thresholds

    # ------------------------------------------------------------------
    # Save best checkpoint
    # ------------------------------------------------------------------
    if best_state is None:
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(output_path, label_columns, best_thresholds)
    print(f"\nBest val F1 : {best_val_f1:.4f}")
    print(f"Checkpoint  : {output_path}")
    print(f"Thresholds  : {[round(t, 3) for t in best_thresholds]}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the NCAS Indication Classifier")
    p.add_argument("--train",  required=True,  help="Path to training CSV")
    p.add_argument("--val",    default=None,   help="Optional validation CSV (default: 20% split)")
    p.add_argument("--output", required=True,  help="Output checkpoint path (.pt)")
    p.add_argument("--epochs", type=int,   default=20,  help="Training epochs (default: 20)")
    p.add_argument("--lr",     type=float, default=1e-5, help="Learning rate (default: 1e-5)")
    p.add_argument("--batch",  type=int,   default=8,   help="Batch size (default: 8)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        train_file=args.train,
        output_path=args.output,
        val_file=args.val,
        num_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch,
    )

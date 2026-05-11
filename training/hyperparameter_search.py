#!/usr/bin/env python3
"""
hyperparameter_search.py — Grid search over learning rate and batch size.

Performs a grid search over:
  - Learning rates: [1e-5, 2e-5, 3e-5, 5e-5]
  - Batch sizes   : [8, 16, 32]

Each configuration is trained for `--epochs` epochs on 80% of the training
data; the remaining 20% is used for threshold optimisation and F1 evaluation.
The best configuration is saved to `--output`.

Usage
-----
    python training/hyperparameter_search.py \
        --train data/train.csv \
        --output best_model.pt \
        [--epochs 20]

Results are written to hyperparameter_results.csv in the working directory.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ncas_indication.model import (
    BASE_MODEL_NAME,
    ClinicalBERTClassifier,
    ClinicalTextDataset,
    calculate_class_weights,
    find_optimal_thresholds,
)

try:
    from sklearn.metrics import f1_score
    from transformers import AutoTokenizer
except ImportError as e:
    sys.exit(f"Missing dependency: {e}\nRun: pip install -r requirements.txt")

NON_LABEL_COLS = {"row_number", "antimicrobial_indication", "null"}
VAL_SPLIT = 0.20
RANDOM_SEED = 42


def run_config(
    train_texts, train_labels,
    val_texts, val_labels,
    label_columns, class_weights,
    tokenizer, device,
    lr: float, batch_size: int, num_epochs: int,
) -> tuple[float, list[float]]:
    """Train one configuration and return (best_val_f1, optimal_thresholds)."""
    train_ds = ClinicalTextDataset(train_texts, train_labels, tokenizer)
    val_ds   = ClinicalTextDataset(val_texts,   val_labels,   tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = ClinicalBERTClassifier(n_labels=len(label_columns)).to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    criterion = nn.BCELoss(weight=class_weights.to(device))

    best_f1 = 0.0
    best_thresholds = [0.5] * len(label_columns)
    best_state = None

    for epoch in range(num_epochs):
        model.train()
        for batch in tqdm(train_loader, desc=f"  Epoch {epoch+1}", leave=False):
            optimizer.zero_grad()
            loss = criterion(
                model(batch["input_ids"].to(device), batch["attention_mask"].to(device)),
                batch["labels"].to(device),
            )
            loss.backward()
            optimizer.step()

        thresholds = find_optimal_thresholds(model, val_loader, device, len(label_columns))

        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                probs = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                for row in probs.cpu().numpy():
                    all_preds.append([1 if p > t else 0 for p, t in zip(row, thresholds)])
                all_true.extend(batch["labels"].numpy())

        val_f1 = f1_score(np.array(all_true), np.array(all_preds), average="weighted", zero_division=0)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_thresholds = thresholds
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    return best_f1, best_thresholds, best_state


def main() -> None:
    p = argparse.ArgumentParser(description="Hyperparameter grid search for the Indication Classifier")
    p.add_argument("--train",  required=True,  help="Training CSV file")
    p.add_argument("--output", required=True,  help="Output checkpoint for the best model (.pt)")
    p.add_argument("--epochs", type=int, default=20, help="Epochs per configuration (default: 20)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    df = pd.read_csv(args.train)
    if "null" in df.columns:
        df = df[df["null"] == 0]
    label_columns = [c for c in df.columns if c not in NON_LABEL_COLS]

    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    split = int(len(df) * (1 - VAL_SPLIT))
    train_df = df.iloc[:split].reset_index(drop=True)
    val_df   = df.iloc[split:].reset_index(drop=True)

    train_texts  = train_df["antimicrobial_indication"].tolist()
    val_texts    = val_df["antimicrobial_indication"].tolist()
    train_labels = train_df[label_columns].values.tolist()
    val_labels   = val_df[label_columns].values.tolist()
    class_weights = calculate_class_weights(train_labels)

    learning_rates = [1e-5, 2e-5, 3e-5, 5e-5]
    batch_sizes    = [8, 16, 32]
    grid = list(itertools.product(learning_rates, batch_sizes))

    print(f"\nGrid search: {len(grid)} configurations × {args.epochs} epochs\n")

    records = []
    best_overall_f1 = 0.0
    best_overall_state = None
    best_overall_thresholds = [0.5] * len(label_columns)
    best_lr = learning_rates[0]
    best_bs = batch_sizes[0]

    for i, (lr, bs) in enumerate(grid, 1):
        print(f"[{i}/{len(grid)}] lr={lr}  batch={bs}")
        val_f1, thresholds, state = run_config(
            train_texts, train_labels,
            val_texts, val_labels,
            label_columns, class_weights,
            tokenizer, device,
            lr=lr, batch_size=bs, num_epochs=args.epochs,
        )
        print(f"         → val F1 = {val_f1:.4f}")
        records.append({"lr": lr, "batch_size": bs, "val_f1": val_f1})

        if val_f1 > best_overall_f1:
            best_overall_f1 = val_f1
            best_overall_state = state
            best_overall_thresholds = thresholds
            best_lr, best_bs = lr, bs

    # Save results table
    results_df = pd.DataFrame(records).sort_values("val_f1", ascending=False)
    results_df.to_csv("hyperparameter_results.csv", index=False)
    print(f"\nResults saved → hyperparameter_results.csv")

    # Save best model
    model = ClinicalBERTClassifier(n_labels=len(label_columns))
    model.load_state_dict(best_overall_state)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(args.output, label_columns, best_overall_thresholds)

    print(f"\nBest configuration : lr={best_lr}  batch={best_bs}")
    print(f"Best val F1        : {best_overall_f1:.4f}")
    print(f"Checkpoint saved   : {args.output}")


if __name__ == "__main__":
    main()

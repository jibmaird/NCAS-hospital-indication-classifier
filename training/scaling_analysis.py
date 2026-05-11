#!/usr/bin/env python3
"""
scaling_analysis.py — Learning-curve experiment (varying training-set size).

Trains the model with different fractions of the training data (default:
10 % – 100 % in 10 % increments) and repeats each fraction for multiple
random seeds to estimate variance.  Reports weighted-macro F1 on a fixed
held-out test set.

Usage
-----
    python training/scaling_analysis.py \
        --train data/train.csv \
        --test  data/test.csv  \
        [--proportions 0.1 0.2 0.5 1.0] \
        [--runs 5] \
        [--epochs 20] \
        [--output scaling_results.csv]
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ncas_indication.model import (
    BASE_MODEL_NAME,
    ClinicalBERTClassifier,
    ClinicalTextDataset,
    calculate_class_weights,
    find_optimal_thresholds,
)

try:
    from sklearn.metrics import f1_score, precision_score, recall_score
    from transformers import AutoTokenizer
except ImportError as e:
    sys.exit(f"Missing dependency: {e}\nRun: pip install -r requirements.txt")

NON_LABEL_COLS = {"row_number", "antimicrobial_indication", "null"}
VAL_SPLIT = 0.10   # small validation set used only for threshold selection


def run_once(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_columns: list[str],
    tokenizer,
    device: str,
    proportion: float,
    seed: int,
    num_epochs: int,
    batch_size: int = 8,
    lr: float = 1e-5,
) -> dict:
    rng = np.random.default_rng(seed)
    n_train = max(1, int(len(train_df) * proportion))
    idx = rng.choice(len(train_df), size=n_train, replace=False)
    subset = train_df.iloc[idx].reset_index(drop=True)

    # 10 % validation split for threshold tuning (within the subset)
    n_val = max(1, int(n_train * VAL_SPLIT))
    val_sub   = subset.iloc[:n_val].reset_index(drop=True)
    train_sub = subset.iloc[n_val:].reset_index(drop=True)

    train_texts  = train_sub["antimicrobial_indication"].tolist()
    val_texts    = val_sub["antimicrobial_indication"].tolist()
    train_labels = train_sub[label_columns].values.tolist()
    val_labels   = val_sub[label_columns].values.tolist()

    class_weights = calculate_class_weights(train_labels).to(device)

    train_loader = DataLoader(
        ClinicalTextDataset(train_texts, train_labels, tokenizer),
        batch_size=batch_size, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        ClinicalTextDataset(val_texts, val_labels, tokenizer),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    test_loader = DataLoader(
        ClinicalTextDataset(
            test_df["antimicrobial_indication"].tolist(),
            test_df[label_columns].values.tolist(),
            tokenizer,
        ),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )

    model = ClinicalBERTClassifier(n_labels=len(label_columns)).to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    criterion = nn.BCELoss(weight=class_weights)

    for epoch in range(num_epochs):
        model.train()
        for batch in train_loader:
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
        for batch in test_loader:
            probs = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            for row in probs.cpu().numpy():
                preds = [1 if p > t else 0 for p, t in zip(row, thresholds)]
                if sum(preds) == 0:
                    rel = [p / t for p, t in zip(row, thresholds)]
                    preds[int(np.argmax(rel))] = 1
                all_preds.append(preds)
            all_true.extend(batch["labels"].numpy())

    y_true = np.array(all_true)
    y_pred = np.array(all_preds)

    return {
        "proportion": proportion,
        "n_train": n_train,
        "seed": seed,
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "precision_weighted": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "recall_weighted": round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Scaling analysis for the Indication Classifier")
    p.add_argument("--train",       required=True,  help="Training CSV")
    p.add_argument("--test",        required=True,  help="Test CSV (fixed hold-out)")
    p.add_argument("--proportions", nargs="+", type=float,
                   default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    p.add_argument("--runs",        type=int, default=5,  help="Runs per proportion (default: 5)")
    p.add_argument("--epochs",      type=int, default=20, help="Epochs per run (default: 20)")
    p.add_argument("--output",      default="scaling_results.csv")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    train_df = pd.read_csv(args.train)
    test_df  = pd.read_csv(args.test)

    for df in (train_df, test_df):
        if "null" in df.columns:
            df.drop(df[df["null"] == 1].index, inplace=True)
            df.reset_index(drop=True, inplace=True)

    label_columns = [c for c in train_df.columns if c not in NON_LABEL_COLS]
    print(f"Labels: {label_columns}")
    print(f"Train samples: {len(train_df)}  |  Test samples: {len(test_df)}")

    records = []
    total = len(args.proportions) * args.runs
    done = 0

    for proportion in args.proportions:
        for run_seed in range(args.runs):
            done += 1
            print(f"[{done}/{total}] proportion={proportion:.1f}  seed={run_seed}")
            result = run_once(
                train_df, test_df, label_columns, tokenizer, device,
                proportion=proportion, seed=run_seed, num_epochs=args.epochs,
            )
            records.append(result)
            print(f"         → F1={result['f1_weighted']:.4f}")

    out = pd.DataFrame(records)
    out.to_csv(args.output, index=False)
    print(f"\nResults saved → {args.output}")

    # Summary
    summary = out.groupby("proportion")["f1_weighted"].agg(["mean", "std"]).round(4)
    print("\nScaling summary (weighted F1):\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()

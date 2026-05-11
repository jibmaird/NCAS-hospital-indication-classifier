#!/usr/bin/env python3
"""
evaluate.py — Evaluate the trained model on a labelled held-out test set.

Reports per-label precision / recall / F1, overall weighted metrics, and
writes an error-analysis CSV for qualitative review.

The model checkpoint can be supplied directly (--model) or downloaded
automatically from HuggingFace Hub when omitted.

Usage
-----
    python evaluation/evaluate.py \
        --test  data/test.csv \
        [--model /path/to/model.pt] \
        [--output-dir results/]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ncas_indication.model import ClinicalBERTClassifier, ClinicalTextDataset

try:
    from huggingface_hub import hf_hub_download
    from sklearn.metrics import (
        classification_report,
        f1_score,
        precision_score,
        recall_score,
    )
    from transformers import AutoTokenizer
except ImportError as e:
    sys.exit(f"Missing dependency: {e}\nRun: pip install -r requirements.txt")

HF_REPO_ID  = "jibmaird/NCAS-hospital-indication-classifier"
HF_FILENAME = "indication_classifier_model.pt"
NON_LABEL_COLS = {"row_number", "antimicrobial_indication", "null"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_model(model_path: str | None, device: str):
    if model_path is None:
        print(f"Downloading model from HuggingFace Hub ({HF_REPO_ID}) …")
        model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
    model, label_columns, thresholds = ClinicalBERTClassifier.from_checkpoint(model_path, device=device)
    return model, label_columns, thresholds


def predict_loader(model, loader, device, label_columns, thresholds) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for batch in loader:
            probs = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            for row in probs.cpu().numpy():
                preds = [1 if p > t else 0 for p, t in zip(row, thresholds)]
                if sum(preds) == 0:
                    rel = [p / max(t, 1e-9) for p, t in zip(row, thresholds)]
                    preds[int(np.argmax(rel))] = 1
                all_preds.append(preds)
            all_true.extend(batch["labels"].numpy())
    return np.array(all_preds), np.array(all_true)


def per_label_metrics(y_true: np.ndarray, y_pred: np.ndarray, label_columns: list[str]) -> pd.DataFrame:
    rows = []
    for i, col in enumerate(label_columns):
        rows.append({
            "label":     col,
            "precision": round(precision_score(y_true[:, i], y_pred[:, i], zero_division=0), 4),
            "recall":    round(recall_score(y_true[:, i],    y_pred[:, i], zero_division=0), 4),
            "f1":        round(f1_score(y_true[:, i],        y_pred[:, i], zero_division=0), 4),
            "support":   int(y_true[:, i].sum()),
            "prevalence_pct": round(y_true[:, i].mean() * 100, 2),
        })
    return pd.DataFrame(rows)


def error_analysis(test_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray,
                   label_columns: list[str]) -> pd.DataFrame:
    rows = []
    for i, (true_row, pred_row) in enumerate(zip(y_true, y_pred)):
        if not np.array_equal(true_row, pred_row):
            true_labels = [label_columns[j] for j, v in enumerate(true_row) if v]
            pred_labels = [label_columns[j] for j, v in enumerate(pred_row) if v]
            rows.append({
                "index":        i,
                "text":         test_df.iloc[i]["antimicrobial_indication"],
                "true_labels":  " | ".join(true_labels),
                "pred_labels":  " | ".join(pred_labels),
                "error_type":   _error_type(true_row, pred_row),
            })
    return pd.DataFrame(rows)


def _error_type(true: np.ndarray, pred: np.ndarray) -> str:
    tp = (true * pred).sum()
    fp = ((1 - true) * pred).sum()
    fn = (true * (1 - pred)).sum()
    if tp == 0 and fn > 0 and fp == 0:
        return "false_negative"
    if tp == 0 and fp > 0 and fn == 0:
        return "false_positive"
    return "partial"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate the NCAS Indication Classifier")
    p.add_argument("--test",       required=True,  help="Test CSV with gold labels")
    p.add_argument("--model",      default=None,   help="Local .pt checkpoint (default: HuggingFace)")
    p.add_argument("--output-dir", default="results", help="Directory for output CSVs (default: results/)")
    p.add_argument("--batch",      type=int, default=8)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    model, label_columns, thresholds = load_model(args.model, device)
    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

    test_df = pd.read_csv(args.test)
    if "null" in test_df.columns:
        test_df = test_df[test_df["null"] == 0].reset_index(drop=True)

    # Verify label columns match
    csv_label_cols = [c for c in test_df.columns if c not in NON_LABEL_COLS]
    if set(csv_label_cols) != set(label_columns):
        print("WARNING: Label columns in CSV differ from model labels.")
        print(f"  CSV   : {csv_label_cols}")
        print(f"  Model : {label_columns}")
        # Use intersection, ordered by model
        label_columns = [c for c in label_columns if c in csv_label_cols]

    texts  = test_df["antimicrobial_indication"].fillna("").tolist()
    labels = test_df[label_columns].values.tolist()

    loader = DataLoader(
        ClinicalTextDataset(texts, labels, tokenizer),
        batch_size=args.batch, shuffle=False, num_workers=0,
    )

    y_pred, y_true = predict_loader(model, loader, device, label_columns, thresholds)

    # --- Metrics ---
    overall_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    overall_p  = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    overall_r  = recall_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\nOverall (weighted avg) on {len(test_df)} samples:")
    print(f"  Precision : {overall_p:.4f}")
    print(f"  Recall    : {overall_r:.4f}")
    print(f"  F1        : {overall_f1:.4f}")

    label_perf = per_label_metrics(y_true, y_pred, label_columns)
    print("\nPer-label performance:")
    print(label_perf.to_string(index=False))

    err_df = error_analysis(test_df, y_true, y_pred, label_columns)
    err_rate = len(err_df) / len(test_df) * 100
    print(f"\nError rate: {len(err_df)}/{len(test_df)} ({err_rate:.1f}%)")

    # --- Save outputs ---
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    label_perf.to_csv(out / "label_performance.csv", index=False)
    err_df.to_csv(out / "error_analysis.csv", index=False)

    # Full classification report
    report = classification_report(y_true, y_pred, target_names=label_columns,
                                   zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(out / "classification_report.csv")

    print(f"\nOutputs saved to: {out}/")
    print("  label_performance.csv")
    print("  error_analysis.csv")
    print("  classification_report.csv")


if __name__ == "__main__":
    main()

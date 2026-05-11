#!/usr/bin/env python3
"""
predict.py — Run inference using the published model from HuggingFace Hub.

The model is downloaded automatically from:
  https://huggingface.co/jibmaird/NCAS-hospital-indication-classifier

Usage
-----
    # Single text string
    python inference/predict.py --text "UTI prophylaxis post-renal transplant"

    # CSV file (one text per row in column 'antimicrobial_indication')
    python inference/predict.py \
        --input  inference/example_input.csv \
        --output predictions.csv

    # Use a locally saved checkpoint instead of downloading
    python inference/predict.py \
        --text  "Pneumonia" \
        --model /path/to/model.pt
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
    from transformers import AutoTokenizer
except ImportError as e:
    sys.exit(f"Missing dependency: {e}\nRun: pip install -r requirements.txt")

# ---------------------------------------------------------------------------
# HuggingFace coordinates
# ---------------------------------------------------------------------------

HF_REPO_ID   = "jibmaird/NCAS-hospital-indication-classifier"
HF_FILENAME  = "indication_classifier_model.pt"


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def load_model(model_path: str | None, device: str):
    """Load model from a local path or download from HuggingFace Hub."""
    if model_path is None:
        print(f"Downloading model from HuggingFace Hub ({HF_REPO_ID}) …")
        model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
        print(f"Cached at: {model_path}")

    model, label_columns, thresholds = ClinicalBERTClassifier.from_checkpoint(
        model_path, device=device
    )
    return model, label_columns, thresholds


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def predict_texts(
    texts: list[str],
    model: ClinicalBERTClassifier,
    tokenizer,
    device: str,
    label_columns: list[str],
    thresholds: list[float],
    batch_size: int = 8,
) -> np.ndarray:
    """Return a binary prediction matrix of shape (n_texts, n_labels)."""
    dummy_labels = [[0] * len(label_columns)] * len(texts)
    loader = DataLoader(
        ClinicalTextDataset(texts, dummy_labels, tokenizer),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )

    all_preds = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            probs = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            for row in probs.cpu().numpy():
                preds = [1 if p > t else 0 for p, t in zip(row, thresholds)]
                # Fallback: ensure at least one label is predicted
                if sum(preds) == 0:
                    rel = [p / max(t, 1e-9) for p, t in zip(row, thresholds)]
                    preds[int(np.argmax(rel))] = 1
                all_preds.append(preds)

    return np.array(all_preds)


def format_prediction(pred_row: list[int], label_columns: list[str]) -> str:
    active = [label_columns[i] for i, v in enumerate(pred_row) if v == 1]
    return " | ".join(active) if active else "no indication documented"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Run inference with the NCAS Indication Classifier")
    p.add_argument("--text",  help="Single indication string to classify")
    p.add_argument("--input", help="CSV file with an 'antimicrobial_indication' column")
    p.add_argument("--output", default="predictions.csv",
                   help="Output CSV path when using --input (default: predictions.csv)")
    p.add_argument("--model", default=None,
                   help="Local .pt checkpoint (default: download from HuggingFace)")
    p.add_argument("--batch", type=int, default=8, help="Inference batch size (default: 8)")
    args = p.parse_args()

    if not args.text and not args.input:
        p.error("Provide either --text or --input.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    model, label_columns, thresholds = load_model(args.model, device)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model.bert.config._name_or_path
        if hasattr(model.bert.config, "_name_or_path")
        else "emilyalsentzer/Bio_ClinicalBERT"
    )

    # --- Single text ---
    if args.text:
        preds = predict_texts(
            [args.text], model, tokenizer, device, label_columns, thresholds, batch_size=1
        )
        labels_predicted = format_prediction(preds[0].tolist(), label_columns)
        print(f"\nInput  : {args.text}")
        print(f"Labels : {labels_predicted}")
        for col, val in zip(label_columns, preds[0]):
            marker = "✓" if val else " "
            print(f"  [{marker}] {col}")

    # --- CSV file ---
    if args.input:
        df = pd.read_csv(args.input)
        if "antimicrobial_indication" not in df.columns:
            sys.exit("Column 'antimicrobial_indication' not found in input CSV.")

        texts = df["antimicrobial_indication"].fillna("").tolist()
        preds = predict_texts(
            texts, model, tokenizer, device, label_columns, thresholds, batch_size=args.batch
        )

        for i, col in enumerate(label_columns):
            df[f"pred_{col}"] = preds[:, i]
        df["predicted_labels"] = [
            format_prediction(row.tolist(), label_columns) for row in preds
        ]

        df.to_csv(args.output, index=False)
        print(f"\nPredictions written → {args.output}")
        print(f"Samples classified  : {len(df)}")


if __name__ == "__main__":
    main()

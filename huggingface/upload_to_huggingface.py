#!/usr/bin/env python3
"""
upload_to_huggingface.py — Upload the trained model to HuggingFace Hub.

Steps performed:
  1. Verifies the checkpoint file is valid and prints its metadata
  2. Creates the HuggingFace repository (if it does not already exist)
  3. Uploads the model checkpoint (.pt)
  4. Uploads the model card (huggingface/README.md → Hub README)

Prerequisites
-------------
    pip install huggingface_hub

Then authenticate:
    huggingface-cli login
(Paste your HuggingFace write-access token when prompted.)

Usage
-----
    python huggingface/upload_to_huggingface.py \
        --model  indication_classifier_app/indication_classifier_model.pt \
        [--repo   jibmaird/NCAS-hospital-indication-classifier] \
        [--private]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

try:
    from huggingface_hub import HfApi, create_repo
except ImportError:
    sys.exit("Run: pip install huggingface_hub")

DEFAULT_REPO = "jibmaird/NCAS-hospital-indication-classifier"
CHECKPOINT_FILENAME = "indication_classifier_model.pt"
MODEL_CARD_PATH = Path(__file__).parent / "README.md"


def verify_checkpoint(path: str) -> dict:
    """Load and print checkpoint metadata without building the full model."""
    print(f"\nVerifying checkpoint: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        sys.exit("ERROR: checkpoint does not contain 'model_state_dict'. "
                 "Expected a full checkpoint dict (produced by training/train.py "
                 "or scripts/02_evaluation/19_train_evaluate_heldout_save.py).")

    n_params = sum(p.numel() for p in
                   [v for k, v in ckpt["model_state_dict"].items() if v.dim() > 0])

    info = {
        "n_labels":   ckpt.get("n_labels", "?"),
        "labels":     ckpt.get("label_columns", []),
        "thresholds": ckpt.get("optimal_thresholds", []),
        "base_model": ckpt.get("base_model", "?"),
        "n_params":   n_params,
    }

    print(f"  Base model : {info['base_model']}")
    print(f"  Labels     : {info['labels']}")
    print(f"  Thresholds : {[round(t, 3) for t in info['thresholds']]}")
    print(f"  Parameters : {n_params:,}")
    return info


def upload(model_path: str, repo_id: str, private: bool) -> None:
    info = verify_checkpoint(model_path)

    api = HfApi()

    # Create repo (idempotent)
    print(f"\nCreating / verifying repository: {repo_id}")
    create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    print("  Repository OK.")

    # Upload model checkpoint
    print(f"\nUploading model checkpoint ({Path(model_path).stat().st_size / 1e6:.0f} MB) …")
    api.upload_file(
        path_or_fileobj=model_path,
        path_in_repo=CHECKPOINT_FILENAME,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload trained BioClinicalBERT model checkpoint",
    )
    print(f"  ✓ {CHECKPOINT_FILENAME}")

    # Upload model card
    if MODEL_CARD_PATH.exists():
        print("\nUploading model card (huggingface/README.md) …")
        api.upload_file(
            path_or_fileobj=str(MODEL_CARD_PATH),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload model card",
        )
        print("  ✓ README.md (model card)")
    else:
        print(f"\nWARNING: model card not found at {MODEL_CARD_PATH}. Skipping.")

    url = f"https://huggingface.co/{repo_id}"
    print(f"\nDone!  Model available at: {url}")
    print("\nTo load the model in Python:")
    print(f"  from huggingface_hub import hf_hub_download")
    print(f"  path = hf_hub_download(repo_id='{repo_id}', filename='{CHECKPOINT_FILENAME}')")
    print(f"  # Then load with: ClinicalBERTClassifier.from_checkpoint(path)")


def main() -> None:
    p = argparse.ArgumentParser(description="Upload the NCAS model to HuggingFace Hub")
    p.add_argument("--model",   required=True,
                   help="Path to the .pt checkpoint (e.g. indication_classifier_app/indication_classifier_model.pt)")
    p.add_argument("--repo",    default=DEFAULT_REPO,
                   help=f"HuggingFace repo ID (default: {DEFAULT_REPO})")
    p.add_argument("--private", action="store_true",
                   help="Create a private repository (default: public)")
    args = p.parse_args()

    print("=" * 60)
    print("NCAS Indication Classifier — HuggingFace Upload")
    print("=" * 60)
    print(f"Repository : {args.repo}")
    print(f"Private    : {args.private}")

    upload(args.model, args.repo, args.private)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Antimicrobial Indication Classifier — Desktop Application
==========================================================
Loads the trained Bio_ClinicalBERT multilabel model and classifies
antimicrobial indication text from an Excel file.

The model is loaded from a local .pt file (placed in the same folder
as this script, or selected via the Browse button).  It can be
downloaded from HuggingFace Hub:
  https://huggingface.co/jibmaird/NCAS-hospital-indication-classifier

Post-processing rule
--------------------
After model prediction, 'sepsis' is suppressed from any row that also
has 'respiratory - ioi' OR 'skin and soft tissue - ioi' predicted.
If removing 'sepsis' would leave a row with zero labels the removal is
reverted (safety fallback).

Usage
-----
  python app/indication_classifier_app.py          (launches GUI)
  run.bat                                           (Windows shortcut)
"""

from __future__ import annotations

import os
import re
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Path resolution: prefer a local bert_model/ folder (offline),
# fall back to HuggingFace hub (requires internet on first run).
# ---------------------------------------------------------------------------

_APP_DIR   = Path(__file__).parent
_LOCAL_BERT = _APP_DIR / "bert_model"


def _resolve_base_model(name: str) -> str:
    if _LOCAL_BERT.is_dir() and (_LOCAL_BERT / "config.json").exists():
        return str(_LOCAL_BERT)
    return name


# ---------------------------------------------------------------------------
# Defaults (used when checkpoint does not embed metadata)
# ---------------------------------------------------------------------------

DEFAULT_BASE_MODEL  = "emilyalsentzer/Bio_ClinicalBERT"
DEFAULT_MAX_LENGTH  = 512
DEFAULT_BATCH_SIZE  = 8

DEFAULT_LABEL_COLUMNS = [
    "respiratory - ioi",
    "skin and soft tissue - ioi",
    "urinary tract - ioi",
    "other",
    "sepsis",
    "undifferentiated infection",
    "organism only",
    "no indication documented",
]
DEFAULT_THRESHOLDS = [0.5] * len(DEFAULT_LABEL_COLUMNS)


# ---------------------------------------------------------------------------
# Model architecture (must match the training scripts exactly)
# ---------------------------------------------------------------------------

class ClinicalBERTMultilabel(nn.Module):
    def __init__(self, base_model_name: str, n_labels: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(base_model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_labels)
        self.sigmoid = nn.Sigmoid()

    def _mean_pool(self, hidden, mask):
        mask_exp = mask.unsqueeze(-1).expand(hidden.size()).float()
        return torch.sum(hidden * mask_exp, 1) / torch.clamp(mask_exp.sum(1), min=1e-9)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._mean_pool(out.last_hidden_state, attention_mask)
        return self.sigmoid(self.classifier(self.dropout(pooled)))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class InferenceDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=DEFAULT_MAX_LENGTH):
        self.texts     = [str(t) if pd.notna(t) else "" for t in texts]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].flatten(),
            "attention_mask": enc["attention_mask"].flatten(),
        }


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_checkpoint(pt_path: str) -> dict:
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        return {
            "state_dict":    raw["model_state_dict"],
            "label_columns": raw.get("label_columns", DEFAULT_LABEL_COLUMNS),
            "thresholds":    raw.get("optimal_thresholds", DEFAULT_THRESHOLDS),
            "base_model":    raw.get("base_model", DEFAULT_BASE_MODEL),
            "n_labels":      raw.get("n_labels", len(raw.get("label_columns", DEFAULT_LABEL_COLUMNS))),
        }
    if isinstance(raw, dict):
        return {
            "state_dict":    raw,
            "label_columns": DEFAULT_LABEL_COLUMNS,
            "thresholds":    DEFAULT_THRESHOLDS,
            "base_model":    DEFAULT_BASE_MODEL,
            "n_labels":      len(DEFAULT_LABEL_COLUMNS),
        }
    raise ValueError("Unrecognised .pt format.")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(model, tokenizer, texts, thresholds, label_columns,
                  device="cpu", batch_size=DEFAULT_BATCH_SIZE,
                  max_length=DEFAULT_MAX_LENGTH, progress_cb=None):
    dataset = InferenceDataset(texts, tokenizer, max_length)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_preds, all_probs = [], []

    with torch.no_grad():
        for step, batch in enumerate(loader, 1):
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            for probs in out.cpu().numpy():
                preds = [1 if p > t else 0 for p, t in zip(probs, thresholds)]
                if sum(preds) == 0:
                    rel = [p / max(t, 1e-9) for p, t in zip(probs, thresholds)]
                    preds[int(np.argmax(rel))] = 1
                all_preds.append(preds)
                all_probs.append(probs.tolist())
            if progress_cb:
                progress_cb(step, len(loader))

    return np.array(all_preds, dtype=int), np.array(all_probs, dtype=float)


def apply_sepsis_postprocessing(preds: np.ndarray, label_columns: list[str]) -> np.ndarray:
    """Remove 'sepsis' when a body-site IOI is also predicted (see module docstring)."""
    preds = preds.copy()
    try:
        sepsis_idx  = label_columns.index("sepsis")
        resp_idx    = label_columns.index("respiratory - ioi")
        skin_idx    = label_columns.index("skin and soft tissue - ioi")
    except ValueError:
        return preds   # label schema doesn't include these; skip

    for row in preds:
        if row[sepsis_idx] == 1 and (row[resp_idx] == 1 or row[skin_idx] == 1):
            row[sepsis_idx] = 0
            if row.sum() == 0:
                row[sepsis_idx] = 1   # revert fallback

    return preds


# ---------------------------------------------------------------------------
# Multiple-indication heuristic
# ---------------------------------------------------------------------------

_MULTI_PATTERNS = [
    re.compile(r'\?.*\?', re.DOTALL),
    re.compile(r'ddx', re.IGNORECASE),
    re.compile(r'/'),
    re.compile(r'\+'),
    re.compile(r'\band\b', re.IGNORECASE),
    re.compile(r'\b(vs\.?|versus)\b', re.IGNORECASE),
]


def detect_multiple_indications(text: str) -> int:
    if not isinstance(text, str) or not text.strip():
        return 0
    return int(any(p.search(text) for p in _MULTI_PATTERNS))


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Indication Classifier")
        self.geometry("820x700")
        self.minsize(700, 560)

        self._df         = None
        self._model      = None
        self._tokenizer  = None
        self._ckpt       = None
        self._device     = "cpu"

        self.v_model_path  = tk.StringVar()
        self.v_excel_path  = tk.StringVar()
        self.v_text_col    = tk.StringVar()
        self.v_output_path = tk.StringVar()
        self.v_probs       = tk.BooleanVar(value=False)
        self.v_binary      = tk.BooleanVar(value=False)

        self._build_ui()
        self._log("Ready.  Select a model (.pt) and an Excel file, then click Run.")
        self.after(200, self._auto_detect_model)

    # ------------------------------------------------------------------ UI --

    def _heading(self, parent, text):
        ttk.Label(parent, text=text, font=("Segoe UI", 10, "bold")).pack(
            anchor="w", pady=(8, 2)
        )

    def _file_row(self, parent, label, var, ftypes, save, on_ok=None):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=1)
        ttk.Label(frame, text=label, width=22, anchor="w").pack(side=tk.LEFT)
        ttk.Entry(frame, textvariable=var, width=52).pack(side=tk.LEFT, padx=4)

        def browse():
            path = (
                filedialog.asksaveasfilename(filetypes=ftypes, defaultextension=".xlsx")
                if save
                else filedialog.askopenfilename(filetypes=ftypes)
            )
            if path:
                var.set(path)
                if on_ok:
                    on_ok(path)

        ttk.Button(frame, text="Browse…", command=browse).pack(side=tk.LEFT)

    def _build_ui(self):
        ttk.Style(self).theme_use("clam") if sys.platform == "win32" else None
        outer = ttk.Frame(self, padding=14)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(outer, text="Antimicrobial Indication Classifier",
                  font=("Segoe UI", 13, "bold")).pack(anchor="w")
        ttk.Label(outer,
                  text="BioClinicalBERT multilabel classifier for hospital antimicrobial prescriptions",
                  font=("Segoe UI", 9), foreground="#555").pack(anchor="w")
        ttk.Separator(outer).pack(fill=tk.X, pady=6)

        # Step 1 — Model
        self._heading(outer, "Step 1 — Load Model (.pt)")
        self._file_row(outer, "Model file:", self.v_model_path,
                       [("PyTorch model", "*.pt"), ("All files", "*.*")],
                       save=False, on_ok=lambda p: None)
        self._model_status = ttk.Label(outer, text="No model loaded.",
                                       foreground="#888", font=("Segoe UI", 8, "italic"))
        self._model_status.pack(anchor="w", padx=6, pady=(0, 2))
        ttk.Button(outer, text="Load model", command=self._load_model_action).pack(
            anchor="w", padx=4, pady=(0, 6))

        ttk.Separator(outer).pack(fill=tk.X, pady=4)

        # Step 2 — Input Excel
        self._heading(outer, "Step 2 — Select Excel File")
        self._file_row(outer, "Excel file:", self.v_excel_path,
                       [("Excel", "*.xlsx *.xls"), ("All files", "*.*")],
                       save=False, on_ok=self._on_excel_set)
        col_frame = ttk.Frame(outer)
        col_frame.pack(fill=tk.X, pady=2)
        ttk.Label(col_frame, text="Text column:", width=22, anchor="w").pack(side=tk.LEFT)
        self._col_combo = ttk.Combobox(col_frame, textvariable=self.v_text_col,
                                       state="readonly", width=44)
        self._col_combo.pack(side=tk.LEFT, padx=4)

        ttk.Separator(outer).pack(fill=tk.X, pady=4)

        # Step 3 — Output
        self._heading(outer, "Step 3 — Save Results")
        self._file_row(outer, "Save as:", self.v_output_path,
                       [("Excel", "*.xlsx")], save=True, on_ok=None)
        opts = ttk.Frame(outer)
        opts.pack(fill=tk.X, padx=4)
        ttk.Checkbutton(opts, text="Include per-label probability columns",
                        variable=self.v_probs).pack(anchor="w")
        ttk.Checkbutton(opts, text="Include per-label binary columns",
                        variable=self.v_binary).pack(anchor="w")

        ttk.Separator(outer).pack(fill=tk.X, pady=6)

        # Run button
        self._run_btn = ttk.Button(outer, text="▶  Run Classification",
                                   command=self._run_action)
        self._run_btn.pack(anchor="w", padx=4)

        self._progress = ttk.Progressbar(outer, mode="determinate", length=400)
        self._progress.pack(fill=tk.X, pady=4)

        # Log
        self._heading(outer, "Log")
        log_frame = ttk.Frame(outer)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self._log_box = tk.Text(log_frame, height=8, state="disabled",
                                font=("Consolas", 9), wrap="word")
        sb = ttk.Scrollbar(log_frame, command=self._log_box.yview)
        self._log_box.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._log_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------- events --

    def _log(self, msg: str):
        self._log_box.configure(state="normal")
        self._log_box.insert(tk.END, msg + "\n")
        self._log_box.see(tk.END)
        self._log_box.configure(state="disabled")
        self.update_idletasks()

    def _auto_detect_model(self):
        candidates = sorted(_APP_DIR.glob("*.pt"))
        if candidates:
            pt = candidates[0]
            self.v_model_path.set(str(pt))
            self._log(f"Auto-loading model — please wait…  ({pt.name})")
            threading.Thread(target=self._load_model_thread, daemon=True).start()

    def _on_excel_set(self, path: str):
        try:
            df = pd.read_excel(path, nrows=0)
            cols = list(df.columns)
            self._col_combo["values"] = cols
            guess = next(
                (c for c in cols if "indication" in c.lower() or "text" in c.lower()),
                cols[0] if cols else "",
            )
            self.v_text_col.set(guess)
        except Exception as exc:
            self._log(f"Could not read Excel headers: {exc}")

    def _load_model_action(self):
        path = self.v_model_path.get().strip()
        if not path:
            messagebox.showwarning("No file", "Please browse for a .pt model file first.")
            return
        self._log(f"Loading model: {path}")
        threading.Thread(target=self._load_model_thread, daemon=True).start()

    def _load_model_thread(self):
        try:
            path = self.v_model_path.get().strip()
            ckpt = load_checkpoint(path)
            base = _resolve_base_model(ckpt["base_model"])
            tokenizer = AutoTokenizer.from_pretrained(base)
            model = ClinicalBERTMultilabel(base, ckpt["n_labels"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)

            self._ckpt      = ckpt
            self._model     = model
            self._tokenizer = tokenizer
            self._device    = device

            status = (
                f"Loaded: {Path(path).name}  |  "
                f"{ckpt['n_labels']} labels  |  device: {device}"
            )
            self._model_status.configure(text=status, foreground="#007700")
            self._log(f"Model loaded and ready.  Labels: {ckpt['label_columns']}")
        except Exception:
            err = traceback.format_exc()
            self._log(f"ERROR loading model:\n{err}")
            self._model_status.configure(text="Load failed — see log.", foreground="red")

    def _run_action(self):
        if self._model is None:
            messagebox.showwarning("No model", "Load a model first.")
            return
        excel_path = self.v_excel_path.get().strip()
        text_col   = self.v_text_col.get().strip()
        out_path   = self.v_output_path.get().strip()
        if not excel_path or not text_col or not out_path:
            messagebox.showwarning("Missing fields",
                                   "Fill in the Excel file, text column, and output path.")
            return
        self._run_btn.configure(state="disabled")
        threading.Thread(
            target=self._run_thread,
            args=(excel_path, text_col, out_path),
            daemon=True,
        ).start()

    def _run_thread(self, excel_path, text_col, out_path):
        try:
            self._log(f"Reading: {excel_path}")
            df = pd.read_excel(excel_path)
            self._log(f"  {len(df)} rows  |  column: '{text_col}'")

            texts = df[text_col].tolist()

            def progress_cb(step, total):
                pct = int(step / total * 100)
                self._progress["value"] = pct
                self.update_idletasks()

            self._log("Running inference …")
            preds, probs = run_inference(
                self._model, self._tokenizer, texts,
                self._ckpt["thresholds"], self._ckpt["label_columns"],
                device=self._device,
                progress_cb=progress_cb,
            )

            preds = apply_sepsis_postprocessing(preds, self._ckpt["label_columns"])

            label_columns = self._ckpt["label_columns"]

            # Build output DataFrame
            out_df = df.copy()

            # Predicted label string
            out_df["predicted_indication"] = [
                " | ".join(label_columns[i] for i, v in enumerate(row) if v)
                for row in preds
            ]
            out_df["multiple_indications_flag"] = [
                detect_multiple_indications(t) for t in texts
            ]

            if self.v_binary.get():
                for i, col in enumerate(label_columns):
                    out_df[f"pred_{col}"] = preds[:, i]

            if self.v_probs.get():
                for i, col in enumerate(label_columns):
                    out_df[f"prob_{col}"] = probs[:, i].round(4)

            out_df.to_excel(out_path, index=False)
            self._log(f"Done!  Results saved → {out_path}")
            messagebox.showinfo("Complete", f"Results saved to:\n{out_path}")

        except Exception:
            err = traceback.format_exc()
            self._log(f"ERROR during classification:\n{err}")
            messagebox.showerror("Error", f"Classification failed:\n{err[:300]}")
        finally:
            self._run_btn.configure(state="normal")
            self._progress["value"] = 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = App()
    app.mainloop()

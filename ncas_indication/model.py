"""
Model architecture for the NCAS Hospital Indication Classifier.

Architecture: Bio_ClinicalBERT encoder + mean-pooling + linear classifier + sigmoid.
Supports any number of labels (configured at construction time).

The classifier is multilabel: each output node is independent, and a sample
can be assigned zero or more labels depending on per-label decision thresholds.
A fallback rule ensures at least one label is always returned at inference time.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer

BASE_MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

# Default 8-category label schema used by the final published model.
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


class ClinicalTextDataset(Dataset):
    """PyTorch Dataset that tokenises free-text antimicrobial indications.

    Parameters
    ----------
    texts : list[str]
        Raw indication strings (one per sample).
    labels : list[list[float]]
        Binary label vectors, one per sample.  Pass ``[[0]*n_labels]*len(texts)``
        at inference time when gold labels are unavailable.
    tokenizer : PreTrainedTokenizer
        A HuggingFace tokenizer (typically loaded from *BASE_MODEL_NAME*).
    max_length : int
        Maximum token sequence length; sequences are padded / truncated.
    """

    def __init__(
        self,
        texts: list[str],
        labels: list[list[float]],
        tokenizer,
        max_length: int = 512,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        text = str(self.texts[idx]) if self.texts[idx] is not None else ""
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.FloatTensor(self.labels[idx]),
        }


class ClinicalBERTClassifier(nn.Module):
    """BioClinicalBERT encoder with mean-pooling head for multilabel classification.

    Parameters
    ----------
    n_labels : int
        Number of output labels (binary classifiers).
    base_model : str
        HuggingFace model identifier for the encoder.
    dropout : float
        Dropout probability applied after pooling.
    """

    def __init__(
        self,
        n_labels: int,
        base_model: str = BASE_MODEL_NAME,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.bert = AutoModel.from_pretrained(base_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_labels)
        self.sigmoid = nn.Sigmoid()

    def _mean_pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._mean_pool(outputs.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)
        return self.sigmoid(self.classifier(pooled))

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        path: str,
        label_columns: list[str],
        optimal_thresholds: list[float],
    ) -> None:
        """Save an app-ready checkpoint embedding label and threshold metadata."""
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "label_columns": label_columns,
                "optimal_thresholds": optimal_thresholds,
                "n_labels": len(label_columns),
                "base_model": BASE_MODEL_NAME,
            },
            path,
        )

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu") -> tuple["ClinicalBERTClassifier", list, list]:
        """Load a model from a saved checkpoint.

        Returns
        -------
        model : ClinicalBERTClassifier
        label_columns : list[str]
        optimal_thresholds : list[float]
        """
        ckpt = torch.load(path, map_location=device, weights_only=False)
        label_columns = ckpt.get("label_columns", DEFAULT_LABEL_COLUMNS)
        thresholds = ckpt.get("optimal_thresholds", [0.5] * len(label_columns))
        base_model = ckpt.get("base_model", BASE_MODEL_NAME)

        model = cls(n_labels=len(label_columns), base_model=base_model)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        return model, label_columns, thresholds


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def calculate_class_weights(train_labels: list[list[float]]) -> torch.Tensor:
    """Compute inverse-frequency class weights to handle label imbalance.

    Weights are normalised so their mean is 1.0 across non-zero-frequency labels.
    """
    arr = np.array(train_labels, dtype=float)
    pos = arr.sum(axis=0)
    neg = len(arr) - pos
    weights = np.ones_like(pos)
    mask = pos > 0
    weights[mask] = neg[mask] / pos[mask]
    if mask.any():
        weights[mask] /= weights[mask].mean()
    return torch.FloatTensor(weights)


def find_optimal_thresholds(
    model: ClinicalBERTClassifier,
    val_loader,
    device: str,
    num_labels: int,
    thresholds_to_try: np.ndarray = np.arange(0.1, 0.9, 0.1),
) -> list[float]:
    """Grid-search per-label decision thresholds maximising F1 on a validation set."""
    from sklearn.metrics import precision_score, recall_score

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            probs = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    optimal = []
    for i in range(num_labels):
        best_f1, best_thr = 0.0, 0.5
        for thr in thresholds_to_try:
            preds = (all_probs[:, i] > thr).astype(float)
            p = precision_score(all_labels[:, i], preds, zero_division=0)
            r = recall_score(all_labels[:, i], preds, zero_division=0)
            if p + r > 0:
                f1 = 2 * p * r / (p + r)
                if f1 > best_f1:
                    best_f1, best_thr = f1, float(thr)
        optimal.append(best_thr)

    return optimal

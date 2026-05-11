# NCAS Hospital Indication Classifier

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-Model-yellow)](https://huggingface.co/jibmaird/NCAS-hospital-indication-classifier)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

BioClinicalBERT-based multilabel classifier that automatically categorises
free-text antimicrobial prescription indications from hospital electronic
medical records (EMR) into eight clinically meaningful categories.

Developed at **RMIT University** in collaboration with **The Royal Melbourne Hospital (RMH)**
as part of research into automated antimicrobial stewardship support.

---

## Overview

Manual review of antibiotic prescriptions is time-consuming and difficult to scale.
This classifier automates the categorisation of antimicrobial indication text —
the free-text field that clinicians complete when prescribing antibiotics — into
eight categories that align with antimicrobial stewardship programme objectives.

The model fine-tunes [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT)
using a mean-pooled multilabel classification head trained on ~2,000 manually annotated
records from RMH (2021) and evaluated on an independent held-out set of 600 records
from 2022–2024.

### Label schema (8catb)

| Label | Example indication text |
|-------|------------------------|
| `respiratory - ioi` | "community-acquired pneumonia" |
| `skin and soft tissue - ioi` | "cellulitis right leg" |
| `urinary tract - ioi` | "UTI prophylaxis post-transplant" |
| `other` | "surgical prophylaxis" |
| `sepsis` | "sepsis secondary to pneumonia" |
| `undifferentiated infection` | "febrile neutropenia — source unclear" |
| `organism only` | "MRSA nasal screen positive" |
| `no indication documented` | *(empty or non-clinical text)* |

A record can have **multiple labels** (e.g. `sepsis` + `respiratory - ioi`).

---

## Quick start

### 1 · Install dependencies

```bash
pip install -r requirements.txt
```

### 2 · Run inference on example data

```bash
python inference/predict.py --input inference/example_input.csv --output predictions.csv
```

The model is downloaded automatically from HuggingFace (~430 MB, cached after first run).

### 3 · Classify a single text string

```bash
python inference/predict.py --text "UTI prophylaxis following renal transplant"
```

Expected output:
```
Input  : UTI prophylaxis following renal transplant
Labels : urinary tract - ioi
  [ ] respiratory - ioi
  [ ] skin and soft tissue - ioi
  [✓] urinary tract - ioi
  ...
```

---

## Repository structure

```
NCAS-hospital-indication-classifier/
│
├── ncas_indication/            # Core Python package
│   ├── __init__.py
│   └── model.py                # Model architecture, dataset, training utilities
│
├── inference/
│   ├── predict.py              # Inference from HuggingFace (or local checkpoint)
│   └── example_input.csv       # Synthetic example inputs (9 rows)
│
├── training/
│   ├── train.py                # Fine-tuning script (requires labelled data)
│   ├── hyperparameter_search.py # Grid search over LR / batch size
│   └── scaling_analysis.py     # Learning-curve experiment
│
├── evaluation/
│   └── evaluate.py             # Evaluation on a labelled test set
│
├── app/
│   ├── indication_classifier_app.py   # Desktop GUI (tkinter)
│   ├── requirements.txt
│   ├── setup.bat / run.bat            # Windows shortcuts
│   └── README.md
│
├── huggingface/
│   ├── upload_to_huggingface.py  # Upload script
│   └── README.md                 # HuggingFace model card
│
├── data/
│   └── README.md               # Expected CSV format (no actual data)
│
├── requirements.txt
├── LICENSE                     # Apache 2.0
└── .gitignore
```

---

## Using your own data

The training data is not publicly available. If you have your own annotated dataset
you can retrain or fine-tune the model.

### Data format

See [data/README.md](data/README.md) for the required CSV format.  The minimum
requirement is one column named `antimicrobial_indication` (free text) plus one
binary column per label.

### Train from scratch

```bash
python training/train.py \
    --train  data/train.csv \
    --output my_model.pt \
    --epochs 20 \
    --lr     1e-5 \
    --batch  8
```

### Hyperparameter search

```bash
python training/hyperparameter_search.py \
    --train  data/train.csv \
    --output best_model.pt
```

Tries all combinations of:
- Learning rates: `[1e-5, 2e-5, 3e-5, 5e-5]`
- Batch sizes: `[8, 16, 32]`

Results are written to `hyperparameter_results.csv`.

### Scaling analysis

```bash
python training/scaling_analysis.py \
    --train data/train.csv \
    --test  data/test.csv  \
    --proportions 0.1 0.25 0.5 0.75 1.0 \
    --runs  5
```

### Evaluate on a labelled test set

```bash
python evaluation/evaluate.py \
    --test       data/test.csv \
    --output-dir results/
```

Outputs:
- `results/label_performance.csv` — per-label precision / recall / F1
- `results/error_analysis.csv` — misclassified samples
- `results/classification_report.csv` — full sklearn classification report

---

## Desktop application

A graphical desktop application is available in the `app/` folder.
It allows clinicians and researchers to classify indication text from
an Excel spreadsheet without any command-line interaction.

See [app/README.md](app/README.md) for setup instructions.

**To use the app:**
1. Download the model from [HuggingFace](https://huggingface.co/jibmaird/NCAS-hospital-indication-classifier) and place it in the `app/` folder
2. Run `pip install -r app/requirements.txt`
3. Run `python app/indication_classifier_app.py`

---

## HuggingFace model

The trained model is hosted on HuggingFace Hub:

```
https://huggingface.co/jibmaird/NCAS-hospital-indication-classifier
```

### Downloading in Python

```python
from huggingface_hub import hf_hub_download
from ncas_indication.model import ClinicalBERTClassifier
from transformers import AutoTokenizer

model_path = hf_hub_download(
    repo_id="jibmaird/NCAS-hospital-indication-classifier",
    filename="indication_classifier_model.pt",
)
model, label_columns, thresholds = ClinicalBERTClassifier.from_checkpoint(model_path)
tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
```

### Uploading a new model version (maintainers)

```bash
# 1. Authenticate
huggingface-cli login

# 2. Upload
python huggingface/upload_to_huggingface.py \
    --model indication_classifier_app/indication_classifier_model.pt \
    --repo  jibmaird/NCAS-hospital-indication-classifier
```

---

## Model architecture

```
Input text
    │
    ▼
Bio_ClinicalBERT encoder (emilyalsentzer/Bio_ClinicalBERT)
    │
    ▼ (last hidden states for all tokens)
Mean pooling  (weighted by attention mask)
    │
    ▼  768-dimensional sentence embedding
Dropout (p=0.1)
    │
    ▼
Linear layer  (768 → 8)
    │
    ▼
Sigmoid  (independent per label)
    │
    ▼
Per-label threshold  (optimised on validation set)
    │
    ▼
Binary predictions  (one or more labels)
```

**Fallback guarantee:** if all labels fall below their threshold, the label
with the highest relative confidence (probability / threshold) is selected.

**Post-processing rule:** `sepsis` is suppressed whenever `respiratory - ioi` or
`skin and soft tissue - ioi` is also predicted, reflecting clinical reasoning
that body-site infections take precedence over the non-specific `sepsis` label.

---

## Training details

| Setting | Value |
|---------|-------|
| Base encoder | emilyalsentzer/Bio_ClinicalBERT |
| Learning rate | 1e-5 |
| Batch size | 8 |
| Epochs | 20 |
| Optimiser | AdamW |
| Loss | Weighted binary cross-entropy (inverse-frequency weights) |
| Val split | 20% of training data |
| Threshold search | Grid [0.1, 0.2, …, 0.8] per label, maximising F1 |
| Training set | ~1,998 labelled records (RMH 2021) |
| Independent test | 600 records (RMH 2022, 2023, 2024 — 200 each) |

---

## Citation

If you use this code or model in your research, please cite:

```bibtex
@article{ncas_indication_classifier_2025,
  title   = {Automated Classification of Antimicrobial Prescription Indications
             Using BioClinicalBERT},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {2025},
  note    = {Under review}
}
```

---

## Limitations

- Trained and evaluated on records from a single Australian tertiary hospital.
  Performance may differ in other healthcare settings or language variants.
- This is a **research tool**, not a validated clinical decision-support system.
  All clinical decisions must remain with qualified healthcare professionals.
- The training data is not publicly available due to patient privacy restrictions.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

The underlying [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) model
is also released under MIT License by Emily Alsentzer et al.

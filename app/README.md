# Indication Classifier — Desktop Application

A Windows / macOS / Linux desktop application that classifies antimicrobial
indication text from an Excel spreadsheet using the trained BioClinicalBERT model.

## What you need

| Item | Notes |
|------|-------|
| Python 3.10 or later | https://www.python.org/downloads |
| The model file (.pt) | Download from HuggingFace (see below) |
| An Excel file (.xlsx or .xls) | With a column containing indication text |

## Getting the model

Download `indication_classifier_model.pt` from HuggingFace:

```
https://huggingface.co/jibmaird/NCAS-hospital-indication-classifier
```

Place the downloaded `.pt` file in this `app/` folder.  The application
will detect and load it automatically at startup.

## First-time setup

Install dependencies (once only):

```bash
pip install -r requirements.txt
```

Or on Windows, double-click **setup.bat**.

> Note: The first run downloads the Bio_ClinicalBERT base encoder (~400 MB)
> and caches it locally.  All subsequent runs are instant.

## Running the application

```bash
python indication_classifier_app.py
```

Or on Windows, double-click **run.bat**.

## Using the application

1. **Step 1 — Load Model**: The model file in this folder is auto-detected.
   Click *Load model* if it is not loaded automatically.
2. **Step 2 — Select Excel File**: Browse for your `.xlsx` file.
   The application will detect the indication text column automatically.
3. **Step 3 — Save Results**: Choose a filename for the output Excel.
4. Click **▶ Run Classification**.

The output file contains all original columns plus:

| Column | Description |
|--------|-------------|
| `predicted_indication` | Predicted label(s), pipe-separated |
| `multiple_indications_flag` | 1 if the text likely contains multiple indications |
| `pred_<label>` (optional) | Binary prediction per label |
| `prob_<label>` (optional) | Model confidence score per label |

## Post-processing rule

`sepsis` is suppressed whenever `respiratory - ioi` or
`skin and soft tissue - ioi` is also predicted for the same row.
If removing `sepsis` would leave a row with zero labels, the removal is
reverted (safety fallback).

## Label schema (8 categories)

1. respiratory — infection of indication
2. skin and soft tissue — infection of indication
3. urinary tract — infection of indication
4. other
5. sepsis
6. undifferentiated infection
7. organism only
8. no indication documented

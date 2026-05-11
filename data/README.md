# Data directory

This directory is intentionally empty in the public repository.

The training data cannot be shared due to patient privacy restrictions.
The data consists of de-identified antimicrobial prescription records from
The Royal Melbourne Hospital.

## Expected data format

Training and evaluation scripts expect CSV files with the following structure:

### Required column
| Column | Type | Description |
|--------|------|-------------|
| `antimicrobial_indication` | string | Free-text clinical indication for antimicrobial use |

### Label columns (one per category — binary 0/1)
| Column | Description |
|--------|-------------|
| `respiratory - ioi` | Respiratory infection of indication |
| `skin and soft tissue - ioi` | Skin/soft-tissue infection |
| `urinary tract - ioi` | Urinary tract infection |
| `other` | Other indication |
| `sepsis` | Sepsis / bacteraemia |
| `undifferentiated infection` | Undifferentiated infection |
| `organism only` | Organism identified, no syndrome |
| `no indication documented` | No indication documented |

### Optional columns (silently ignored by scripts)
- `row_number` — original row index
- `null` — if 1, the row is excluded from training/evaluation (unannotatable)

### Example rows

```
row_number,antimicrobial_indication,respiratory - ioi,skin and soft tissue - ioi,urinary tract - ioi,other,sepsis,undifferentiated infection,organism only,no indication documented
1,pneumonia treatment,1,0,0,0,0,0,0,0
2,UTI prophylaxis,0,0,1,0,0,0,0,0
3,sepsis secondary to pneumonia,1,0,0,0,1,0,0,0
4,"",0,0,0,0,0,0,0,0
```

A multi-label example (row 3 above) shows that a single record can
simultaneously receive `sepsis` and `respiratory - ioi`.

## Synthetic example file

An example input file for inference (no labels required) is provided at:

```
inference/example_input.csv
```

This file contains nine synthetic indication strings that demonstrate the
expected input format for the inference script.

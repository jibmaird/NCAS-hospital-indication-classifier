"""
NCAS Hospital Indication Classifier
====================================
BioClinicalBERT-based multilabel classifier for antimicrobial prescription
indication text from hospital electronic medical records.
"""

from .model import ClinicalBERTClassifier, ClinicalTextDataset

__all__ = ["ClinicalBERTClassifier", "ClinicalTextDataset"]

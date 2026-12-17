"""Handwritten digit recognition: preprocessing -> segmentation -> HOG + SVM classification."""
from .pipeline import DigitRecognizer

__all__ = ["DigitRecognizer"]
__version__ = "1.0.0"

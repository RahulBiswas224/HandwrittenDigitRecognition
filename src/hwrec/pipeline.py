"""End-to-end recogniser: image -> string of digits."""
from pathlib import Path
from typing import List

import joblib
import numpy as np

from .features import hog_features
from .preprocess import preprocess
from .segment import Glyph, segment

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "hog_svm.joblib"


class DigitRecognizer:
    def __init__(self, model_path=MODEL_PATH, denoise: bool = True, binarize_method: str = "adaptive"):
        self.clf = joblib.load(model_path)
        self.denoise = denoise
        self.method = binarize_method

    def classify(self, glyph_images: np.ndarray) -> np.ndarray:
        return self.clf.predict(hog_features(glyph_images))

    def read(self, img: np.ndarray):
        """Return (text, glyphs, stages) where stages = (gray, denoised, binary)."""
        gray, den, bw = preprocess(img, self.denoise, self.method)
        glyphs: List[Glyph] = segment(bw)
        if not glyphs:
            return "", [], (gray, den, bw)
        preds = self.classify(np.stack([g.image for g in glyphs]))
        return "".join(str(int(p)) for p in preds), glyphs, (gray, den, bw)

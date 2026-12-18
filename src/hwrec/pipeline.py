"""End-to-end recogniser: image -> string of digits."""
from pathlib import Path
from typing import List

import joblib
import numpy as np

from .features import hog_features
from .preprocess import crop_to_page, preprocess
from .segment import Glyph, segment

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "hog_svm.joblib"


class DigitRecognizer:
    def __init__(self, model_path=MODEL_PATH, denoise: bool = True, binarize_method: str = "adaptive",
                 block: int = 31, c: int = 12, faint_frac: float = 0.0, edge_frac: float = 0.0):
        self.clf = joblib.load(model_path)
        self.denoise = denoise
        self.method = binarize_method
        self.block, self.c = block, c
        self.edge_frac = edge_frac
        self.faint_frac = faint_frac        # >0: drop shapes much fainter than the darkest ink (show-through, pencil)

    def classify(self, glyph_images: np.ndarray) -> np.ndarray:
        return self.clf.predict(hog_features(glyph_images))

    def read(self, img: np.ndarray, roi=None, auto_crop: bool = False):
        """Return (text, glyphs, stages) where stages = (gray, denoised, binary).

        roi=(x, y, w, h) crops to that box first; auto_crop=True crops a photo to the paper sheet.
        """
        if roi is not None:
            x, y, w, h = roi
            img = img[y:y + h, x:x + w]
        elif auto_crop:
            img, _ = crop_to_page(img)
        gray, den, bw = preprocess(img, self.denoise, self.method, self.block, self.c)
        glyphs: List[Glyph] = segment(bw, edge_frac=self.edge_frac)
        if self.faint_frac and glyphs:
            glyphs = self._drop_faint(glyphs, den, bw)
        if not glyphs:
            return "", [], (gray, den, bw)
        preds = self.classify(np.stack([g.image for g in glyphs]))
        return "".join(str(int(p)) for p in preds), glyphs, (gray, den, bw)

    def _drop_faint(self, glyphs, den, bw):
        """Keep glyphs whose ink is at least `faint_frac` as dark (vs. their paper) as the darkest glyph."""
        contrast = []
        for g in glyphs:
            x, y, w, h = (int(v) for v in g.box)
            region, ink = den[y:y + h, x:x + w], bw[y:y + h, x:x + w] > 0
            if ink.sum() < 10 or (~ink).sum() < 10:
                contrast.append(0.0)
                continue
            contrast.append(float(np.median(region[~ink]) - np.mean(region[ink])))
        top = max(contrast)
        return [g for g, c in zip(glyphs, contrast) if c >= self.faint_frac * top]

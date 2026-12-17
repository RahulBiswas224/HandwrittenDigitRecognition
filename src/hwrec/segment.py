"""Step 2 - segmentation: connected components -> reading order -> 28x28 MNIST-style crops."""
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class Glyph:
    box: tuple          # x, y, w, h
    image: np.ndarray   # 28x28 uint8, white ink on black


def _to_mnist(mask: np.ndarray) -> np.ndarray:
    """Scale longest side to 20 px, then centre by centre-of-mass inside 28x28 (MNIST convention)."""
    h, w = mask.shape
    s = 20.0 / max(h, w)
    small = cv2.resize(mask, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), np.uint8)
    y0, x0 = (28 - small.shape[0]) // 2, (28 - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        canvas = cv2.warpAffine(canvas, np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]]), (28, 28))
    return canvas


def segment(bw: np.ndarray, min_area: int = 40, min_height_ratio: float = 0.25) -> List[Glyph]:
    """Split a binary mask (ink=255) into digit crops ordered top-to-bottom, left-to-right."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    comps = [(i, *stats[i, :4], stats[i, 4]) for i in range(1, n) if stats[i, 4] >= min_area]
    if not comps:
        return []
    tallest = max(c[4] for c in comps)
    comps = [c for c in comps if c[4] >= min_height_ratio * tallest]   # drop dots / specks

    # group into text lines using vertical centres
    comps.sort(key=lambda c: c[2] + c[4] / 2)
    lines, cur = [], [comps[0]]
    for c in comps[1:]:
        prev_cy = np.mean([k[2] + k[4] / 2 for k in cur])
        if (c[2] + c[4] / 2) - prev_cy > 0.6 * tallest:
            lines.append(cur); cur = [c]
        else:
            cur.append(c)
    lines.append(cur)

    glyphs = []
    for line in lines:
        for i, x, y, w, h, _ in sorted(line, key=lambda c: c[1]):
            crop = ((labels[y:y + h, x:x + w] == i) * 255).astype(np.uint8)
            crop = cv2.GaussianBlur(crop, (0, 0), 0.7)                 # anti-alias like MNIST
            glyphs.append(Glyph((x, y, w, h), _to_mnist(crop)))
    return glyphs

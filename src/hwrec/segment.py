"""Step 2 - segmentation: group stroke fragments -> reading order -> 28x28 MNIST-style crops."""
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


def segment(bw: np.ndarray, min_area: int = 40, min_height_ratio: float = 0.4,
            group_frac: float = 0.005, edge_frac: float = 0.0) -> List[Glyph]:
    """Split a binary mask (ink=255) into digit crops ordered top-to-bottom, left-to-right.

    1. Thin or broken strokes are glued together by a small dilation, so one digit = one group.
    2. Page-sized shapes (borders, folds) and shapes touching the image edge are ignored.
    3. Shapes much shorter than the tallest remaining shape (dots, specks, small print) are dropped.
    """
    H, W = bw.shape
    em = max(1, int(round(edge_frac * min(H, W))))                   # extra margin: writing near the crop edge is usually a neighbour
    k = max(3, int(round(group_frac * max(H, W))) | 1)               # odd kernel, ~0.5% of image width
    grouped = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    comps = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        ink = int(np.count_nonzero(bw[y:y + h, x:x + w]))
        if ink < min_area:
            continue
        if w * h > 0.15 * H * W:                                       # page border / fold
            continue
        if x <= em or y <= em or x + w >= W - em or y + h >= H - em:   # cut off by / hugging the image edge
            continue
        comps.append((x, y, w, h))
    if not comps:
        return []
    tallest = max(c[3] for c in comps)
    comps = [c for c in comps if c[3] >= min_height_ratio * tallest]

    # group into text lines using vertical centres, then sort left to right
    comps.sort(key=lambda c: c[1] + c[3] / 2)
    lines, cur = [], [comps[0]]
    for c in comps[1:]:
        prev_cy = np.mean([q[1] + q[3] / 2 for q in cur])
        if (c[1] + c[3] / 2) - prev_cy > 0.6 * tallest:
            lines.append(cur); cur = [c]
        else:
            cur.append(c)
    lines.append(cur)

    glyphs = []
    for line in lines:
        for x, y, w, h in sorted(line, key=lambda c: c[0]):
            crop = bw[y:y + h, x:x + w].copy()
            # MNIST strokes are thick (~1/7 of the digit height); pen strokes in a photo are thin
            t = max(1, int(round(max(h, w) / 14)))
            if t > 1:
                crop = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t)))
            crop = cv2.GaussianBlur(crop, (0, 0), 0.7)                 # anti-alias like MNIST
            glyphs.append(Glyph((x, y, w, h), _to_mnist(crop)))
    return glyphs

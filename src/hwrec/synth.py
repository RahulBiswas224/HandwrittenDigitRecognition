"""Synthetic scanned 'forms' built from MNIST test digits, with controllable degradation."""
import cv2
import numpy as np


def make_form(digits: np.ndarray, labels: np.ndarray, rng, n_lines: int = 2, per_line: int = 6,
              size: int = 56):
    """Place digits on a white page. Returns (page uint8 gray, ground-truth string)."""
    gap = 18
    W = per_line * (size + gap) + gap
    H = n_lines * (size + 40) + 40
    page = np.full((H, W), 255, np.uint8)
    truth = []
    idx = rng.choice(len(digits), n_lines * per_line, replace=False)
    k = 0
    for r in range(n_lines):
        for c in range(per_line):
            d = cv2.resize(digits[idx[k]], (size, size), interpolation=cv2.INTER_CUBIC)
            y = 30 + r * (size + 40) + int(rng.integers(-4, 5))
            x = gap + c * (size + gap) + int(rng.integers(-3, 4))
            region = page[y:y + size, x:x + size]
            np.minimum(region, 255 - d, out=region)          # dark ink on white paper
            truth.append(str(int(labels[idx[k]])))
            k += 1
    return page, "".join(truth)


def degrade(page: np.ndarray, rng, salt_pepper: float = 0.0, gauss_sigma: float = 0.0,
            illumination: float = 0.0) -> np.ndarray:
    """Add salt-and-pepper noise, Gaussian noise and an uneven-lighting gradient."""
    out = page.astype(np.float32)
    if illumination:
        h, w = out.shape
        ramp = np.linspace(1.0, 1.0 - illumination, w, dtype=np.float32)[None, :]
        out *= ramp
    if gauss_sigma:
        out += rng.normal(0, gauss_sigma, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if salt_pepper:
        m = rng.random(out.shape)
        out[m < salt_pepper / 2] = 0
        out[m > 1 - salt_pepper / 2] = 255
    return out


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

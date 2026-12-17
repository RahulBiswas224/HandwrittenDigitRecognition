"""End-to-end evaluation on synthetic noisy forms:  python scripts/evaluate_pipeline.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hwrec import DigitRecognizer
from hwrec.data import load_mnist
from hwrec.synth import degrade, levenshtein, make_form

ROOT = Path(__file__).resolve().parents[1]
FORMS = 150         # forms per condition (12 digits each)
CONDITIONS = {
    "clean":                dict(),
    "salt&pepper 2%":       dict(salt_pepper=0.02),
    "salt&pepper 5%":       dict(salt_pepper=0.05),
    "salt&pepper 10%":      dict(salt_pepper=0.10),
    "gaussian sigma=25":    dict(gauss_sigma=25),
    "uneven light 45%":     dict(illumination=0.45),
    "combined":             dict(salt_pepper=0.03, gauss_sigma=15, illumination=0.35),
}


def run(rec, digits, labels, kwargs, seed=7):
    rng = np.random.default_rng(seed)          # page layout / digit choice: identical in every condition
    nrng = np.random.default_rng(seed + 1000)  # noise
    exact = errs = total = seg_ok = 0
    for _ in range(FORMS):
        page, truth = make_form(digits, labels, rng)
        page = degrade(page, nrng, **kwargs)
        text, glyphs, _ = rec.read(page)
        exact += text == truth
        seg_ok += len(glyphs) == len(truth)
        errs += levenshtein(text, truth); total += len(truth)
    return {"char_accuracy": 100 * (1 - errs / total), "form_exact": 100 * exact / FORMS,
            "segmentation_ok": 100 * seg_ok / FORMS}


def main():
    _, _, xte, yte = load_mnist()
    full = DigitRecognizer(denoise=True, binarize_method="adaptive")
    base = DigitRecognizer(denoise=False, binarize_method="otsu")
    res = {}
    for name, kw in CONDITIONS.items():
        res[name] = {"with_preprocessing": run(full, xte, yte, kw), "baseline_otsu_only": run(base, xte, yte, kw)}
        print(name, {k: round(v["char_accuracy"], 2) for k, v in res[name].items()})
    (ROOT / "results" / "pipeline_results.json").write_text(json.dumps(res, indent=2))

    # stage visualisation on a combined-degradation form
    rng = np.random.default_rng(3)
    page, truth = make_form(xte, yte, rng)
    noisy = degrade(page, rng, **CONDITIONS["combined"])
    text, glyphs, (gray, den, bw) = full.read(noisy)
    fig = plt.figure(figsize=(12, 6.2))
    for i, (im, t) in enumerate([(noisy, "1. Noisy scan"), (den, "2. Noise removed"), (bw, "3. Binarised")]):
        ax = fig.add_subplot(3, 3, i + 1) if False else fig.add_axes([0.02 + i * 0.325, 0.55, 0.31, 0.4])
        ax.imshow(im, cmap="gray"); ax.set_title(t, fontsize=10); ax.axis("off")
    n = len(glyphs)
    for i, g in enumerate(glyphs):
        ax = fig.add_axes([0.03 + i * (0.94 / max(n, 1)), 0.18, 0.94 / max(n, 1) - 0.01, 0.25])
        ax.imshow(g.image, cmap="gray"); ax.axis("off")
        ax.set_title(text[i], fontsize=12, color="tab:green" if i < len(truth) and text[i] == truth[i] else "tab:red")
    fig.text(0.5, 0.08, f"4. Segmented 28x28 glyphs and predictions   |   truth: {truth}   predicted: {text}", ha="center", fontsize=10)
    fig.savefig(ROOT / "results" / "figure_pipeline.png", dpi=110); plt.close(fig)

    # conditions bar chart
    names = list(CONDITIONS)
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - w / 2, [res[n]["with_preprocessing"]["char_accuracy"] for n in names], w, label="With denoising + adaptive threshold")
    ax.bar(x + w / 2, [res[n]["baseline_otsu_only"]["char_accuracy"] for n in names], w, label="Otsu only (no denoising)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right"); ax.set_ylabel("Character accuracy (%)")
    ax.set_ylim(0, 102); ax.legend(loc="lower left"); plt.tight_layout()
    fig.savefig(ROOT / "results" / "figure_robustness.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()

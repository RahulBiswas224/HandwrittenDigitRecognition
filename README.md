# Handwritten Digit Recognition for Form Processing

> Noise removal → binarization → digit segmentation → HOG + SVM classification. Built with OpenCV, scikit-image, and scikit-learn.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

A complete pipeline that reads handwritten digits from scanned forms and phone photos (Project 7: *Handwritten Digit and Character Recognition System*).
It cleans a noisy scan, separates the digits, and classifies each one.

![pipeline](results/figure_pipeline.png)

## Project structure

```text
HandwrittenDigitRecognition
├── data
│   └── .gitkeep
├── models
│   └── .gitkeep
├── results
│   ├── classifier_results.json
│   ├── figure_pipeline.png
│   ├── figure_robustness.png
│   └── pipeline_results.json
├── scripts
│   ├── evaluate_pipeline.py
│   ├── recognize.py
│   └── train.py
├── src
│   └── hwrec
│       ├── __init__.py
│       ├── data.py
│       ├── features.py
│       ├── pipeline.py
│       ├── preprocess.py
│       ├── segment.py
│       └── synth.py
├── test_images
│   ├── my_scan.jpg
│   ├── my_scan1.jpg
│   ├── my_scan2.jpg
│   ├── my_scan3.jpg
│   ├── my_scan4.jpg
│   ├── my_scan5.jpg
│   ├── my_scan6.jpg
│   ├── my_scan7.jpg
│   └── my_scan8.jpg
├── tests
│   └── test_pipeline.py
├── .gitignore
├── LICENSE
├── README.md
└── pyproject.toml
```

## Pipeline

| Stage | What it does | File |
|---|---|---|
| Preprocess | optional page crop (`--photo`) → grayscale → median + Gaussian denoise → adaptive threshold → morphological open/close | `src/hwrec/preprocess.py` |
| Segment | connected components → drop specks & edge artifacts → reading order → 28×28 MNIST-style crops | `src/hwrec/segment.py` |
| Features | HOG, 324 values per digit | `src/hwrec/features.py` |
| Classify | RBF-SVM trained on MNIST | `scripts/train.py`, `src/hwrec/pipeline.py` |

## Quick start

```bash
git clone [https://github.com/RahulBiswas224/HandwrittenDigitRecognition.git](https://github.com/RahulBiswas224/HandwrittenDigitRecognition.git)
cd HandwrittenDigitRecognition

python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# source .venv/Scripts/activate    # Windows (Git Bash)
# .venv\Scripts\activate           # Windows (CMD / PowerShell)

pip install -e ".[dev]"

python scripts/train.py                                                                    # downloads MNIST, trains SVM (~1-2 min), saves models/hog_svm.joblib
python scripts/recognize.py test_images/my_scan.jpg                                        # default (flat-scan) mode
python scripts/recognize.py test_images/my_scan.jpg --photo --out test_images/stages.png   # phone photo mode + save binary mask
```

To run phone-photo recognition across all sample images in `test_images/` (Bash / Git Bash):

```bash
for f in test_images/my_scan*.jpg; do
  echo "=== $f ==="
  python scripts/recognize.py "$f" --photo
done
```

Add `--baselines` to `train.py` to also compare kNN and MLP, run `python scripts/evaluate_pipeline.py` for the noise-robustness experiment, and run `pytest` for the unit tests.

## Results (measured with this code)

**Isolated digits, MNIST test set (10,000 images)**

| Method | Accuracy |
|---|---|
| **HOG + SVM** | **98.38 %** |
| Pixels + MLP (256-128) | 97.92 % |
| Pixels + 3-NN | 97.05 % |
| HOG + 3-NN | 96.77 % |

**End-to-end character accuracy on 150 synthetic noisy forms (1,800 digits per condition)**

| Condition | Full pipeline | Otsu only (no denoising) |
|---|---|---|
| Clean | 96.89 | 96.17 |
| Salt & pepper 2 % | 96.83 | 93.56 |
| Salt & pepper 5 % | 96.67 | 77.78 |
| Salt & pepper 10 % | 96.56 | **29.89** |
| Gaussian σ = 25 | 96.33 | 96.17 |
| Uneven light 45 % | 97.11 | **73.56** |
| Combined | 96.67 | 89.50 |

Median filtering is what rescues heavy salt-and-pepper noise, and adaptive thresholding is what rescues uneven lighting.

**Real photo tests (three phone photos; additional samples `my_scan1.jpg`–`my_scan8.jpg` are in `test_images/`):**

| Photo | Truth | Read by `--photo` |
|---|---|---|
| 7 digits in two lines (patterned cloth) | 4738102 | 7738102 (6 of 7; the open-top 4 became a 7) |
| 1 large digit, faint writing showing through the page and notes on the neighbouring page | 3 | 3 (correct) |
| 1 tall, narrow digit (474×1280 px) | 4 | 1 (vertical stem dominates after 28×28 scaling) |

The photo-mode settings were tuned while looking at the first two images, so this is a demonstration, not an independent benchmark.

## Limitations

- Digits only (0–9). Letters need EMNIST training data.
- Forms are synthetic, made from MNIST digits; real scans may score lower.
- Touching digits merge into one component and are not split; broken strokes can create extra glyphs (4 of 150 clean test forms).
- Segmentation expects dark ink on a light page. For photos use `--photo`, write with a thick dark pen, and fill the frame with plain paper.
- MNIST has thick strokes, so thin pen strokes are thickened before classification; faint, unusual, or very tall narrow handwriting styles (e.g., an elongated 4) are read less reliably.

## License

MIT
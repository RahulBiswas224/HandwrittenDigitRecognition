# Handwritten Digit Recognition for Form Processing

> Noise removal → binarization → digit segmentation → HOG + SVM classification. Built with OpenCV, scikit-image and scikit-learn.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

A complete pipeline that reads handwritten digits from scanned forms (Project 7: *Handwritten Digit and Character Recognition System*).
It cleans a noisy scan, separates the digits, and classifies each one.

![pipeline](results/figure_pipeline.png)

## Pipeline

| Stage | What it does | File |
|---|---|---|
| Preprocess | grayscale → median + Gaussian denoise → adaptive threshold → morphological open/close | `src/hwrec/preprocess.py` |
| Segment | connected components → drop specks → reading order → 28×28 MNIST-style crops | `src/hwrec/segment.py` |
| Features | HOG, 324 values per digit | `src/hwrec/features.py` |
| Classify | RBF-SVM trained on MNIST | `scripts/train.py`, `src/hwrec/pipeline.py` |

## Quick start

```bash
git clone https://github.com/<your-username>/handwritten-digit-recognition.git
cd HandwrittenDigitRecognition
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python scripts/train.py                  # downloads MNIST, trains the SVM (~1 min), saves models/hog_svm.joblib
python scripts/recognize.py my_scan.png  # prints the digits found, e.g. "5 digits found -> 40291"
```
Add `--baselines` to `train.py` to also compare kNN and MLP, and run `python scripts/evaluate_pipeline.py` for the noise-robustness experiment. Run `pytest` for the 5 unit tests.

## Results (measured with this code)

**Isolated digits, MNIST test set (10,000 images)**

| Method | Accuracy |
|---|---|
| **HOG + SVM** | **98.38 %** |
| Pixels + MLP (256-128) | 97.92 % |
| Pixels + 3-NN | 97.05 % |
| HOG + 3-NN | 96.77 % |

**End-to-end character accuracy on 150 synthetic noisy forms (1,800 digits per condition)**

| Condition | Full pipeline | Otsu only |
|---|---|---|
| Clean | 96.78 | 96.50 |
| Salt & pepper 10 % | 96.67 | 95.17 |
| Gaussian σ = 25 | 96.67 | 96.39 |
| Uneven light 45 % | 96.56 | **42.00** |
| Combined | 96.61 | 95.67 |

Adaptive thresholding is what rescues uneven lighting; median filtering helps with heavy impulse noise.

## Limitations

* Digits only (0–9). Letters need EMNIST training data.
* Forms are synthetic, made from MNIST digits; real scans may score lower.
* Touching digits merge into one component and are not split; broken strokes can create extra glyphs (6 % of clean test forms).
* Segmentation expects dark ink on a light page.

## Report

The project report is in [`docs/`](docs/): a Word version in IEEE two-column format and a plain-language PDF.

## License
MIT

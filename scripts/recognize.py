"""Read digits from an image file:  python scripts/recognize.py scan.png [--out stages.png]"""
import argparse

import cv2

from hwrec import DigitRecognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--method", choices=["adaptive", "otsu"], default="adaptive")
    ap.add_argument("--out", help="save the binarised mask for inspection")
    a = ap.parse_args()
    img = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    text, glyphs, (_, _, bw) = DigitRecognizer(binarize_method=a.method).read(img)
    print(f"{len(glyphs)} digits found -> {text}")
    if a.out:
        cv2.imwrite(a.out, bw)


if __name__ == "__main__":
    main()

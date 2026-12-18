"""Read digits from an image file.

  python scripts/recognize.py scan.png                    # a flat scan
  python scripts/recognize.py photo.jpg --photo           # phone photo of a sheet on a table
  python scripts/recognize.py photo.jpg --photo --out stages.png   # also save the black-and-white mask
"""
import argparse

import cv2

from hwrec import DigitRecognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--method", choices=["adaptive", "otsu"], default="adaptive")
    ap.add_argument("--photo", action="store_true",
                    help="phone photo of a sheet of paper: crop to the paper + more sensitive threshold")
    ap.add_argument("--roi", help="x,y,w,h box to read, e.g. --roi 260,300,880,540")
    ap.add_argument("--out", help="save the binarised mask for inspection")
    a = ap.parse_args()

    img = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
    opts = {"block": 51, "c": 4, "faint_frac": 0.5, "edge_frac": 0.03} if a.photo else {}
    rec = DigitRecognizer(binarize_method=a.method, **opts)
    text, glyphs, (_, _, bw) = rec.read(img, roi=roi, auto_crop=a.photo)
    print(f"{len(glyphs)} digits found -> {text}")
    if a.out:
        cv2.imwrite(a.out, bw)


if __name__ == "__main__":
    main()

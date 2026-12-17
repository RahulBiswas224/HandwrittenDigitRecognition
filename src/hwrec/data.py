"""MNIST loader (IDX files). Downloads once into ./data if the files are missing."""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = ["train-images-idx3-ubyte", "train-labels-idx1-ubyte",
         "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _fetch(name: str) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{name}.gz"
    if not path.exists():
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(BASE + name + ".gz", path)
    return path


def _read(name: str, image: bool) -> np.ndarray:
    with gzip.open(_fetch(name), "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    return raw[16:].reshape(-1, 28, 28) if image else raw[8:]


def load_mnist():
    """Return (x_train, y_train, x_test, y_test); images are uint8 28x28, white digit on black."""
    return (_read(FILES[0], True), _read(FILES[1], False),
            _read(FILES[2], True), _read(FILES[3], False))

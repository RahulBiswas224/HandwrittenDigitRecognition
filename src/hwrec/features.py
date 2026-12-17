"""Step 3 - HOG (Histogram of Oriented Gradients) features for 28x28 digit images."""
import numpy as np
from skimage.feature import hog


def hog_features(images: np.ndarray) -> np.ndarray:
    """(N, 28, 28) uint8 -> (N, 324) float32  [9 orientations, 7x7 cells, 2x2 blocks]."""
    return np.array([hog(im, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2),
                         block_norm="L2-Hys") for im in images], dtype=np.float32)

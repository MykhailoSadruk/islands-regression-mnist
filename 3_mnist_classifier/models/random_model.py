"""Model that returns a random digit."""

import numpy as np

from interface import DigitClassificationInterface

IMAGE_SIZE = 28
CROP_SIZE = 10
CROP_START = (IMAGE_SIZE - CROP_SIZE) // 2
CROP_END = CROP_START + CROP_SIZE


class RandomModel(DigitClassificationInterface):
    """Return a random digit for the 10x10 center crop of the image."""

    def __init__(self, seed: int | None = None) -> None:
        """Create the model. A fixed seed makes the predictions reproducible."""
        self._rng = np.random.default_rng(seed)

    def predict(self, image: np.ndarray) -> int:
        """Return a random digit (0-9) for an image of shape (28, 28, 1)."""
        return self._classify(self._center_crop(image))

    def _classify(self, crop: np.ndarray) -> int:
        """Classify a (10, 10) crop. The answer is random by design."""
        return int(self._rng.integers(0, 10))

    @staticmethod
    def _center_crop(image: np.ndarray) -> np.ndarray:
        """Return the (10, 10) center of a (28, 28, 1) image."""
        return image[CROP_START:CROP_END, CROP_START:CROP_END, 0]

"""Contract shared by all digit classification models."""

from abc import ABC, abstractmethod

import numpy as np


class DigitClassificationInterface(ABC):
    """Contract that every digit classification model must follow.

    All models receive the same input. A model that needs another format, such
    as a flat vector or a crop, converts the image itself, so adding a model
    never requires changes in the code that calls it.
    """

    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        """Return a digit (0-9) for an image of shape (28, 28, 1)."""

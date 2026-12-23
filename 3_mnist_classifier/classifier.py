"""Single entry point for all digit classification models."""

from typing import Any

import numpy as np

from interface import DigitClassificationInterface
from models import CNNModel, RandomForestModel, RandomModel

IMAGE_SHAPE = (28, 28, 1)


class DigitClassifier:
    """Classify digits with the algorithm chosen by name.

    The input and output are the same for every algorithm: an image of shape
    (28, 28, 1) and an integer from 0 to 9.
    """

    # To add a model, implement DigitClassificationInterface and register it here.
    _ALGORITHMS: dict[str, type[DigitClassificationInterface]] = {
        "cnn": CNNModel,
        "rf": RandomForestModel,
        "rand": RandomModel,
    }

    def __init__(self, algorithm: str, **model_kwargs: Any) -> None:
        """Create a classifier.

        Args:
            algorithm: "cnn", "rf" or "rand".
            **model_kwargs: passed to the model, for example
                DigitClassifier("cnn", weights_path="cnn.pt").

        Raises:
            ValueError: if the algorithm is unknown.
        """
        if algorithm not in self._ALGORITHMS:
            available = ", ".join(self._ALGORITHMS)
            raise ValueError(f"unknown algorithm {algorithm!r}, available: {available}")
        self._model = self._ALGORITHMS[algorithm](**model_kwargs)

    def train(self, *args: Any, **kwargs: Any) -> None:
        """Training is out of scope for this task.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError("training is not implemented, pass a trained model instead")

    def predict(self, image: np.ndarray) -> int:
        """Return a digit (0-9) for an image of shape (28, 28, 1).

        Raises:
            TypeError: if the image is not a numpy array.
            ValueError: if the image has a different shape.
        """
        if not isinstance(image, np.ndarray):
            raise TypeError(f"image must be a numpy array, got {type(image).__name__}")
        if image.shape != IMAGE_SHAPE:
            raise ValueError(f"image must have shape {IMAGE_SHAPE}, got {image.shape}")
        return self._model.predict(image)

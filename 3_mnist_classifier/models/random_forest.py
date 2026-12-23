"""Random forest for digit classification (scikit-learn)."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from interface import DigitClassificationInterface

N_PIXELS = 28 * 28


class RandomForestModel(DigitClassificationInterface):
    """Digit classifier based on a random forest.

    Without `model_path` a placeholder forest is used, so the predictions are
    valid digits but have no meaning. With a trained forest, the pixels must
    have the same scale as during training.
    """

    def __init__(self, model_path: str | Path | None = None) -> None:
        """Load a saved forest or build a placeholder.

        Open only files from a trusted source: joblib can run code on load.
        """
        if model_path is not None:
            self._forest: RandomForestClassifier = joblib.load(model_path)
        else:
            self._forest = self._build_placeholder()

    def predict(self, image: np.ndarray) -> int:
        """Return a digit (0-9) for an image of shape (28, 28, 1)."""
        pixels = image.reshape(N_PIXELS)
        # scikit-learn expects a batch, so the 1-d vector becomes a single row.
        return int(self._forest.predict(pixels[np.newaxis, :])[0])

    @staticmethod
    def _build_placeholder() -> RandomForestClassifier:
        """Fit a small forest on random noise that contains all ten classes.

        An unfitted scikit-learn forest raises NotFittedError on predict, and
        real training is out of scope for this task.
        """
        rng = np.random.default_rng(42)
        noise = rng.random((200, N_PIXELS))
        labels = np.arange(200) % 10
        return RandomForestClassifier(n_estimators=10, random_state=42).fit(noise, labels)

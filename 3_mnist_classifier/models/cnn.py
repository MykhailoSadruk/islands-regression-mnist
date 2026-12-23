"""Convolutional neural network for digit classification (PyTorch)."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from interface import DigitClassificationInterface


class _DigitCNN(nn.Module):
    """Two convolutional blocks followed by two linear layers."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16 x 14 x 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 x 7 x 7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Return class scores of shape (N, 10) for a (N, 1, 28, 28) batch."""
        return self.layers(batch)


class CNNModel(DigitClassificationInterface):
    """Digit classifier based on a convolutional neural network.

    Without `weights_path` the network keeps its random initial weights, so the
    predictions are valid digits but have no meaning. With trained weights, the
    pixels must have the same scale as during training.
    """

    def __init__(self, weights_path: str | Path | None = None) -> None:
        """Create the network and optionally load a saved state_dict."""
        self._network = _DigitCNN()
        if weights_path is not None:
            # weights_only=True: a regular pickle can run arbitrary code.
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            self._network.load_state_dict(state_dict)
        self._network.eval()

    def predict(self, image: np.ndarray) -> int:
        """Return a digit (0-9) for an image of shape (28, 28, 1)."""
        with torch.no_grad():
            scores = self._network(self._to_tensor(image))
        # Softmax is not needed: it does not change which score is the largest.
        return int(scores.argmax(dim=1).item())

    @staticmethod
    def _to_tensor(image: np.ndarray) -> torch.Tensor:
        """Convert a (28, 28, 1) image to a (1, 1, 28, 28) float tensor.

        PyTorch expects channels before height and width, plus a batch axis.
        """
        array = np.ascontiguousarray(image, dtype=np.float32)
        return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

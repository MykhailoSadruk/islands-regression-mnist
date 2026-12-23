"""Tests for DigitClassifier and its models.

Accuracy is not tested: the models are not trained.
"""

from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier

from classifier import DigitClassifier
from interface import DigitClassificationInterface
from models import CNNModel, RandomForestModel, RandomModel
from models.cnn import _DigitCNN

ALGORITHMS = ("cnn", "rf", "rand")


@pytest.fixture
def images() -> np.ndarray:
    """Return 20 random images of shape (28, 28, 1)."""
    return np.random.default_rng(0).random((20, 28, 28, 1))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_predict_returns_digit(algorithm: str, dtype: type) -> None:
    image = np.ones((28, 28, 1), dtype=dtype)
    result = DigitClassifier(algorithm).predict(image)
    assert type(result) is int
    assert 0 <= result <= 9


@pytest.mark.parametrize("model_class", [CNNModel, RandomForestModel, RandomModel])
def test_models_implement_interface(model_class: type) -> None:
    assert isinstance(model_class(), DigitClassificationInterface)


def test_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        DigitClassificationInterface()


def test_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="cnn, rf, rand"):
        DigitClassifier("svm")


@pytest.mark.parametrize("shape", [(28, 28), (1, 28, 28), (32, 32, 1)])
def test_wrong_image_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="must have shape"):
        DigitClassifier("rand").predict(np.zeros(shape))


def test_image_must_be_numpy_array() -> None:
    with pytest.raises(TypeError, match="numpy array"):
        DigitClassifier("rand").predict([[0] * 28] * 28)


def test_train_is_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        DigitClassifier("rand").train()


def test_center_crop_takes_central_pixels() -> None:
    image = np.arange(28 * 28).reshape(28, 28, 1)
    crop = RandomModel._center_crop(image)
    assert crop.shape == (10, 10)
    # 9 rows or columns are left on each side: (28 - 10) / 2.
    assert crop[0, 0] == 9 * 28 + 9
    assert crop[-1, -1] == 18 * 28 + 18


def test_random_model_is_reproducible_with_seed(images: np.ndarray) -> None:
    first, second = RandomModel(seed=1), RandomModel(seed=1)
    assert [first.predict(i) for i in images] == [second.predict(i) for i in images]


def test_cnn_loads_saved_weights(tmp_path: Path, images: np.ndarray) -> None:
    network = _DigitCNN()
    # Bias the output towards 7, so random initial weights cannot pass the test.
    with torch.no_grad():
        network.layers[-1].bias[7] += 100.0
    path = tmp_path / "cnn.pt"
    torch.save(network.state_dict(), path)

    classifier = DigitClassifier("cnn", weights_path=path)
    assert [classifier.predict(i) for i in images] == [7] * len(images)


def test_random_forest_loads_saved_model(tmp_path: Path, images: np.ndarray) -> None:
    # A forest that knows one class differs from the placeholder with ten.
    forest = RandomForestClassifier(n_estimators=2, random_state=0)
    forest.fit(np.zeros((2, 784)), [7, 7])
    path = tmp_path / "rf.joblib"
    joblib.dump(forest, path)

    classifier = DigitClassifier("rf", model_path=path)
    assert [classifier.predict(i) for i in images] == [7] * len(images)

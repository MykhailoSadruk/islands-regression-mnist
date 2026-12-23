# MNIST classifier

`DigitClassifier` takes the name of an algorithm and returns a digit for a 28x28x1 image. The input and the output are the same for every algorithm.

The models are not trained: the task asks for the structure, not for quality. Without trained weights the answers are valid digits from 0 to 9, but they have no meaning.

## Setup

Python 3.12 or newer is required, because the pinned `numpy` and `scikit-learn` need it. The project was checked on Python 3.13. PyTorch is a large download.

From this directory, on Windows (PowerShell):

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

On Linux or macOS:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. It only affects the current window.

## Run

Start `python` in this directory:

```python
import numpy as np
from classifier import DigitClassifier

image = np.zeros((28, 28, 1))

for algorithm in ("cnn", "rf", "rand"):
    print(algorithm, DigitClassifier(algorithm).predict(image))
```

It prints one digit per algorithm. The digits for `cnn` and `rand` change between runs.

Trained models are passed by path:

```python
DigitClassifier("cnn", weights_path="cnn.pt")       # state_dict of the same network
DigitClassifier("rf", model_path="forest.joblib")   # scikit-learn forest for 784 pixels
DigitClassifier("rand", seed=42)                    # reproducible random answers
```

Pixels must have the same scale as during training. Open only `.joblib` files you trust: they can run code on load.

## Check

    python -m pytest -v

The tests cover the output type and range, wrong input, the interface, the center crop, and loading saved models. They do not measure accuracy.

## How it works

| Algorithm | Class | What the model receives |
| --- | --- | --- |
| `cnn` | `CNNModel` | PyTorch tensor. The 28x28x1 image is reordered to channels first, 1x28x28, as PyTorch expects. |
| `rf` | `RandomForestModel` | 1-d numpy array of length 784 |
| `rand` | `RandomModel` | 10x10 numpy array, the center crop |

| Rule | What happens |
| --- | --- |
| Interface | Every model implements `DigitClassificationInterface` with one method, `predict`. |
| Input conversion | Each model converts the image itself, so `DigitClassifier` does not know their formats. |
| Validation | `DigitClassifier` checks the image once for all models. Not a numpy array is a `TypeError`, a wrong shape is a `ValueError`. |
| Unknown algorithm | `ValueError` with the list of available names. |
| Training | `DigitClassifier.train` raises `NotImplementedError`, as the task asks. |
| Random forest without a file | A small forest is fitted on random noise, because scikit-learn cannot predict with an unfitted one. |

## How to add a model

1. Create a class in `models/` that implements `DigitClassificationInterface`.
2. Export it in `models/__init__.py`.
3. Add one line to `_ALGORITHMS` in `classifier.py`.

The code that uses `DigitClassifier` does not change.

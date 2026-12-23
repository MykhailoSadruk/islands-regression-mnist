# islands-regression-mnist

Solutions to a Data Science Engineer test assignment: three independent tasks in one repository.

| Task | Approach | Result |
| --- | --- | --- |
| [1. Counting islands](1_counting_islands/) | Breadth-first search over four neighbors | O(M * N) time, all task examples pass |
| [2. Regression on tabular data](2_tabular_regression/) | Data analysis, then linear regression on two features | Holdout RMSE 1.2e-13, against 29.0 for the mean baseline |
| [3. MNIST classifier](3_mnist_classifier/) | One interface, three interchangeable models | Same input and output for `cnn`, `rf` and `rand` |

## Run

Python 3.12 or newer is required. The project was checked on Python 3.13.

    git clone https://github.com/MykhailoSadruk/islands-regression-mnist.git
    cd islands-regression-mnist

Each task has its own `requirements.txt`, so counting islands does not need PyTorch. The README of each task has the full setup. In short, from the directory of a task:

    python -m venv .venv
    .venv\Scripts\Activate.ps1          # Windows PowerShell
    source .venv/bin/activate           # Linux or macOS
    python -m pip install -r requirements.txt

Use the activation line for your system. Then:

| Directory | Command | Expected |
| --- | --- | --- |
| `1_counting_islands` | `python -m pytest` | 27 passed |
| `2_tabular_regression` | `python predict.py` | 10,000 predictions in `predictions.csv` |
| `2_tabular_regression` | `python -m pytest` | 11 passed |
| `3_mnist_classifier` | `python -m pytest` | 23 passed |

The scripts and the notebook of task 2 need `train.csv` and `hidden_test.csv` from the assignment in `2_tabular_regression/data/`; the tests do not. The files are not in the repository because of their size. The trained model and the predictions are.

## Main decisions

| Decision | Why |
| --- | --- |
| Diagonal cells are not connected | Example 2 of the task has three diagonal cells and expects 3 islands. |
| Queue instead of recursion | A large island would exceed Python's recursion limit. |
| Linear regression instead of boosting | The analysis shows that `target = x6^2 + x7` exactly. A more complex model would only approximate it. |
| `features.py` shared by both scripts | Training and prediction cannot build features differently. |
| Each MNIST model converts its own input | A new model does not require changes in `predict` of `DigitClassifier`. |

## In half an hour

1. [1_counting_islands/islands.py](1_counting_islands/islands.py) and its tests.
2. [2_tabular_regression/notebooks/eda.ipynb](2_tabular_regression/notebooks/eda.ipynb): opens on GitHub with all plots, nothing to run. Then `train.py` and `predict.py`.
3. [3_mnist_classifier/classifier.py](3_mnist_classifier/classifier.py) and `interface.py`, then any model in `models/`.

## What is missing

- The MNIST models are not trained, so their answers have no meaning. The task asks not to implement training.
- `features.py` is written for this dataset. Other data would need its own analysis first.

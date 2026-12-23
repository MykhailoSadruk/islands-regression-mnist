# Islands, regression, MNIST

The repository solves three separate tasks of a Data Science Engineer test assignment. The first counts islands on a map. The second predicts a number from 53 anonymized features. The third puts three digit classifiers behind one class.

There is no interface. Everything runs from the terminal. Python 3.12 or newer is enough to run and check the project; it was checked on Python 3.13 on Windows.

## Setup

    git clone https://github.com/MykhailoSadruk/islands-regression-mnist.git
    cd islands-regression-mnist

Create and activate an environment. In Windows PowerShell:

    python -m venv .venv
    .venv\Scripts\Activate.ps1

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. It only affects the current window.

On Linux or macOS:

    python3 -m venv .venv
    source .venv/bin/activate

Install the dependencies of all three tasks:

    python -m pip install -r 1_counting_islands/requirements.txt -r 2_tabular_regression/requirements.txt -r 3_mnist_classifier/requirements.txt

PyTorch is a large download and is needed only for task 3. Each task also has its own `requirements.txt` and README, so it can be set up alone.

## Run

All commands start from the repository root.

### 1. Counting islands

In Windows PowerShell:

    "3 4`n0 0 0 1`n0 0 1 1`n0 1 0 1" | python 1_counting_islands/islands.py

On Linux, macOS or Git Bash:

    printf '3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n' | python 1_counting_islands/islands.py

Expected output: `2`.

### 2. Regression

The data is not in the repository: `train.csv` is 75 MB. Put `train.csv` and `hidden_test.csv` from the assignment into `2_tabular_regression/data/`, then:

    python 2_tabular_regression/predict.py
    python 2_tabular_regression/train.py

`predict.py` works without training, because the trained model is in the repository. It writes 10,000 rows to `2_tabular_regression/predictions.csv`. That file is already there too, and a new run gives the same numbers.

Expected result of `train.py`, RMSE on a 20% holdout:

| Model | RMSE |
| --- | --- |
| Mean baseline | 29.0038 |
| Linear regression, 53 raw features | 29.0154 |
| Linear regression, `x6^2` and `x7` | 1.2e-13 |

The last value is floating-point rounding error, so its digits may differ between machines.

### 3. MNIST classifier

    cd 3_mnist_classifier
    python -c "import numpy as np; from classifier import DigitClassifier; print(DigitClassifier('cnn').predict(np.zeros((28, 28, 1))))"
    cd ..

It prints one digit from 0 to 9. Replace `cnn` with `rf` or `rand` to use another model.

## Check

From the repository root:

    python -m pytest -q

Expected: `61 passed`. The tests do not need the CSV files.

| Tests | What they check |
| --- | --- |
| `1_counting_islands` | The three examples from the task, edge cases, a 1000 x 1000 island, invalid input. |
| `2_tabular_regression` | Features, training and prediction from start to end, the saved model, wrong input. |
| `3_mnist_classifier` | The same input and output for every algorithm, wrong input, loading saved models. Accuracy is not checked. |

## Input and output

| Task | Input | Output |
| --- | --- | --- |
| Islands | `M N` and the matrix, from standard input | One number |
| Regression | CSV with columns `6` and `7`; other columns are ignored | CSV with one column, `target`, in the same row order |
| MNIST | Algorithm name `cnn`, `rf` or `rand`, and a numpy array of shape (28, 28, 1) | One integer from 0 to 9 |

Invalid input gives a clear error in every task. The scripts exit with a non-zero code.

## How a result is calculated

| Rule | What happens |
| --- | --- |
| Neighbors | Only the four sides connect land. Example 2 of the task has three diagonal cells and expects 3 islands. |
| Counting | Every unvisited land cell starts a breadth-first search that marks its whole island. Time is O(M * N). |
| Target | `target = x6^2 + x7`. The largest error over all 90,000 training rows is 1.4e-14. The other 51 features are not used. |
| Model | Linear regression on `x6^2` and `x7`. It recovers the coefficients 1 and 1 from the data; the formula is not written in the scripts. |
| Same features | `train.py` and `predict.py` both use `features.py`, so they cannot build features differently. |
| Digit classifier | `DigitClassifier` checks the image once and passes it to the chosen model. |
| Image format | Each model converts the image itself: a tensor for `cnn`, 784 numbers for `rf`, the 10x10 center for `rand`. |

## Decisions

- **A queue, not recursion.** A large island would exceed Python's recursion limit.
- **No features dropped by correlation.** Feature `6` has almost zero correlation with the target, because the relationship is a symmetric parabola. The notebook shows how it was found.
- **No boosting.** On the raw features it gives an RMSE of 0.022. It approximates a formula that linear regression recovers exactly.
- **An interface for the digit models.** A new model is a class with `predict` and one line in the list of algorithms.

## Where to start

After the tests pass, the code is easiest to read in this order:

1. Islands: `1_counting_islands/islands.py`.
2. Regression: [eda.ipynb](2_tabular_regression/notebooks/eda.ipynb), which opens on GitHub with all plots, then `features.py`, `train.py` and `predict.py`.
3. MNIST: `3_mnist_classifier/interface.py`, `classifier.py`, then any file in `models/`.

Details of each task are in its README: [islands](1_counting_islands/README.md), [regression](2_tabular_regression/README.md), [MNIST](3_mnist_classifier/README.md). The commit history was not squashed: each task has its own branch and merge.

## What is missing

The MNIST models are not trained, so their answers have no meaning. The task asks not to implement training. Trained weights can be passed by path.

`features.py` is written for this dataset. Other data would need its own analysis first.

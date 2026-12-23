# Regression on tabular data

The model predicts `target` from 53 anonymized features. The metric is RMSE.

The data analysis found an exact relationship: `target = x6^2 + x7`, where `x6` and `x7` are columns `6` and `7`. The other 51 features are not needed. Linear regression on `x6^2` and `x7` recovers the formula from the data.

## Setup

Python 3.12 or newer is required, because the pinned `numpy` and `scikit-learn` need it. The project was checked on Python 3.13.

From this directory, on Windows (PowerShell):

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

On Linux or macOS:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. It only affects the current window.

Then put the two files from the task here:

    data/train.csv
    data/hidden_test.csv

They are not in the repository: `train.csv` is 75 MB, and data does not belong in git history.

## Run

The trained model is already in the repository, so predictions work right away:

    python predict.py

Expected output: `Saved 10000 predictions to ...predictions.csv`.

To train the model again:

    python train.py

It prints the results table below and overwrites `models/model.joblib`.

| Script | Argument | Default |
| --- | --- | --- |
| `train.py` | `--data` | `data/train.csv` |
| `train.py` | `--model-path` | `models/model.joblib` |
| `predict.py` | `--data` | `data/hidden_test.csv` |
| `predict.py` | `--model-path` | `models/model.joblib` |
| `predict.py` | `--output` | `predictions.csv` |

The default paths are relative to the scripts, so they can be started from any directory.

To read the analysis, open [notebooks/eda.ipynb](notebooks/eda.ipynb) on GitHub: it is saved with all outputs. To run it again:

    python -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb

## Check

    python -m pytest -v

The tests cover feature engineering, training and prediction from start to end, the saved model, and wrong input. They use small generated files, so the CSV files from the task are not needed.

## Results

RMSE on a 20% holdout (`random_state=42`):

| Model | RMSE |
| --- | --- |
| Mean baseline | 29.0038 |
| Linear regression, 53 raw features | 29.0154 |
| Linear regression, `x6^2` and `x7` | 1.2e-13 |

The last value is floating-point rounding error, so its digits may differ between machines. The two linear regressions differ only in their features: the gain comes from squaring `x6`, not from the model.

After the evaluation, the final model is trained on all 90,000 rows.

The formula was found on the full training file, so the holdout is not fully independent of the analysis. Repeating the search on the 80% training part alone selects the same feature `6`, and the formula then holds on every holdout row with an error of at most 1.4e-14.

For comparison, `HistGradientBoostingRegressor` with default settings on the 53 raw features gives 0.022 on the same holdout. This was a separate check and is not part of `train.py`. Boosting gets close, but it approximates a formula that linear regression recovers exactly.

## How the relationship was found

| Step | What it showed |
| --- | --- |
| Linear correlation | Close to zero for every feature, at most 0.012. A symmetric curve is invisible to correlation, so nothing was dropped here. |
| Average target in 50 bins | Only feature `6` stands out. |
| Scatter plot of feature `6` | A parabola. |
| `target - x6^2` | Equal to feature `7`. |
| Check on every row | The largest error of the formula is 1.4e-14. |

This is not target leakage: both features are regular inputs and are present in `hidden_test.csv`.

## Output format

`predictions.csv` has one column, `target`, and 10,000 rows in the same order as `hidden_test.csv`.

## Files

| File | Purpose |
| --- | --- |
| `notebooks/eda.ipynb` | Exploratory data analysis |
| `features.py` | Feature engineering shared by training and prediction |
| `train.py` | Evaluates the models, trains and saves the final one |
| `predict.py` | Loads the model and writes predictions |
| `models/model.joblib` | Trained model |
| `test_regression.py` | Tests |
| `predictions.csv` | Predictions for `hidden_test.csv` |

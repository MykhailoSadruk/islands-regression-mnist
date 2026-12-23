"""Train the regression model and save it to disk.

Compares two baselines with the final model on a holdout split, then fits the
final model on all rows.

Usage:
    python train.py [--data data/train.csv] [--model-path models/model.joblib]
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from features import build_features

BASE_DIR = Path(__file__).resolve().parent
TARGET = "target"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def evaluate_models(features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    """Return holdout RMSE for the baselines and the final model.

    The linear regression on raw features is there to show that the gain comes
    from the engineered feature, not from the choice of model.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    mean_model = DummyRegressor(strategy="mean").fit(x_train, y_train)
    raw_model = LinearRegression().fit(x_train, y_train)
    final_model = LinearRegression().fit(build_features(x_train), y_train)

    return {
        "Mean baseline": root_mean_squared_error(y_test, mean_model.predict(x_test)),
        "Linear regression, raw features": root_mean_squared_error(
            y_test, raw_model.predict(x_test)
        ),
        "Linear regression, x6^2 and x7": root_mean_squared_error(
            y_test, final_model.predict(build_features(x_test))
        ),
    }


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Declare and parse command line arguments."""
    parser.add_argument(
        "--data", type=Path, default=BASE_DIR / "data" / "train.csv", help="training CSV"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=BASE_DIR / "models" / "model.joblib",
        help="where to save the model",
    )
    return parser.parse_args()


def main() -> None:
    """Evaluate the models, fit the final one on all rows and save it."""
    parser = argparse.ArgumentParser(description="Train the regression model.")
    args = parse_args(parser)

    if not args.data.is_file():
        parser.error(f"file not found: {args.data}. Put train.csv there or pass --data.")

    data = pd.read_csv(args.data)
    if TARGET not in data.columns:
        parser.error(f"{args.data} has no '{TARGET}' column.")

    features, target = data.drop(columns=TARGET), data[TARGET]

    try:
        scores = evaluate_models(features, target)
        # The holdout is only for the estimate. The saved model uses every row.
        model = LinearRegression().fit(build_features(features), target)
    except ValueError as error:
        parser.error(f"cannot train on {args.data}: {error}")

    print(f"{'Model':<34}{'Holdout RMSE':>14}")
    for name, rmse in scores.items():
        print(f"{name:<34}{rmse:>14.6g}")

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_path)

    print(f"\nFinal model: coefficients {model.coef_}, intercept {model.intercept_:.2g}")
    print(f"Trained on {len(data)} rows, saved to {args.model_path}")


if __name__ == "__main__":
    main()

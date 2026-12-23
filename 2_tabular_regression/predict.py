"""Predict the target for new data with the trained model.

Usage:
    python predict.py [--data data/hidden_test.csv]
                      [--model-path models/model.joblib]
                      [--output predictions.csv]
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from features import build_features

BASE_DIR = Path(__file__).resolve().parent


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Declare and parse command line arguments."""
    parser.add_argument(
        "--data", type=Path, default=BASE_DIR / "data" / "hidden_test.csv", help="input CSV"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=BASE_DIR / "models" / "model.joblib",
        help="trained model; open only files you trust, joblib can run code on load",
    )
    parser.add_argument(
        "--output", type=Path, default=BASE_DIR / "predictions.csv", help="output CSV"
    )
    return parser.parse_args()


def main() -> None:
    """Load the model, predict every input row and save the predictions."""
    parser = argparse.ArgumentParser(description="Predict the target for new data.")
    args = parse_args(parser)

    if not args.data.is_file():
        parser.error(f"file not found: {args.data}. Put hidden_test.csv there or pass --data.")
    if not args.model_path.is_file():
        parser.error(f"model not found: {args.model_path}. Run 'python train.py' first.")

    try:
        features = build_features(pd.read_csv(args.data))
    except ValueError as error:
        parser.error(f"cannot use {args.data}: {error}")
    if features.empty:
        parser.error(f"{args.data} has no rows.")
    # The training data has no gaps, so there is no learned way to fill them.
    if features.isna().any(axis=None):
        parser.error(f"{args.data} has missing values in the columns used by the model.")

    model = joblib.load(args.model_path)
    predictions = pd.DataFrame({"target": model.predict(features)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Saved {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()

"""Tests for feature engineering and the train and predict scripts.

They use small generated files, so the CSV files from the task are not needed.
"""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import predict
import train
from features import build_features


@pytest.fixture
def data() -> pd.DataFrame:
    """Return 200 rows with the relationship from the task and a noise column."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"0": rng.random(200), "6": rng.uniform(-10, 10, 200), "7": rng.random(200)}
    )
    df["target"] = df["6"] ** 2 + df["7"]
    return df


def run(monkeypatch: pytest.MonkeyPatch, main: Callable[[], None], *args: object) -> None:
    """Run a script's main() as if it was started from the terminal."""
    monkeypatch.setattr(sys, "argv", ["script", *map(str, args)])
    main()


def test_build_features() -> None:
    df = pd.DataFrame({"6": [-3.0, 2.0], "7": [0.5, 0.1], "8": [0, 1]}, index=[10, 20])
    original = df.copy()

    result = build_features(df)

    expected = pd.DataFrame({"x6_squared": [9.0, 4.0], "x7": [0.5, 0.1]}, index=[10, 20])
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(df, original)


def test_build_features_names_missing_column() -> None:
    with pytest.raises(ValueError, match="6"):
        build_features(pd.DataFrame({"7": [0.5]}))


def test_train_then_predict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: pd.DataFrame
) -> None:
    train_csv, new_csv = tmp_path / "train.csv", tmp_path / "new.csv"
    model, output = tmp_path / "models" / "model.joblib", tmp_path / "predictions.csv"
    data.to_csv(train_csv, index=False)
    # Reversed rows show that predictions follow the order of the input file.
    new_data = data.iloc[::-1]
    new_data.drop(columns="target").to_csv(new_csv, index=False)

    run(monkeypatch, train.main, "--data", train_csv, "--model-path", model)
    run(monkeypatch, predict.main, "--data", new_csv, "--model-path", model, "--output", output)

    predictions = pd.read_csv(output)
    assert list(predictions.columns) == ["target"]
    np.testing.assert_allclose(predictions["target"], new_data["target"], atol=1e-9)


def test_saved_model_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The model stored in the repository loads and gives known answers."""
    source, output = tmp_path / "new.csv", tmp_path / "predictions.csv"
    pd.DataFrame({"6": [-3.0, 0.0, 5.0], "7": [0.5, 0.25, 0.75]}).to_csv(source, index=False)

    run(monkeypatch, predict.main, "--data", source, "--output", output)

    np.testing.assert_allclose(pd.read_csv(output)["target"], [9.5, 0.25, 25.75], atol=1e-9)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        pytest.param("", "cannot use", id="empty-file"),
        pytest.param("6,7\n", "no rows", id="header-only"),
        pytest.param("6,7\n1.0,\n", "missing values", id="missing-value"),
        pytest.param("7\n0.5\n", "missing required column", id="missing-column"),
    ],
)
def test_predict_rejects_bad_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    content: str,
    message: str,
) -> None:
    source, output = tmp_path / "bad.csv", tmp_path / "predictions.csv"
    source.write_text(content)

    with pytest.raises(SystemExit) as error:
        run(monkeypatch, predict.main, "--data", source, "--output", output)

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("main", [train.main, predict.main], ids=["train", "predict"])
def test_missing_data_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    main: Callable[[], None],
) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, main, "--data", tmp_path / "nope.csv")
    assert "file not found" in capsys.readouterr().err


def test_train_requires_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    data: pd.DataFrame,
) -> None:
    source, model = tmp_path / "train.csv", tmp_path / "model.joblib"
    data.drop(columns="target").to_csv(source, index=False)

    with pytest.raises(SystemExit):
        run(monkeypatch, train.main, "--data", source, "--model-path", model)

    assert "no 'target' column" in capsys.readouterr().err
    assert not model.exists()

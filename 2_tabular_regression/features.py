"""Feature engineering shared by training and inference.

Both scripts import this module, so the model always receives features built in
the same way and training-serving skew is not possible.
"""

import pandas as pd

REQUIRED_COLUMNS = ("6", "7")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return model features: squared feature 6 and raw feature 7.

    The exploratory notebook shows that the other 51 features carry no
    additional information about the target. The input is not modified and its
    index is kept.

    Raises:
        ValueError: if a required column is missing.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {', '.join(missing)}")

    return pd.DataFrame({"x6_squared": df["6"] ** 2, "x7": df["7"]}, index=df.index)

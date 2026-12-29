"""Reusable preprocessing helpers aligned with MealGauge AI model training."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "food_waste_kg"
ID_COLUMNS = ["ID", "date"]


def separate_features_target(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    drop_columns: tuple[str, ...] = tuple(ID_COLUMNS),
):
    """Return X and y after separating the target and dropping identifier/date columns."""
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")

    y = data[target_column].copy()
    X = data.drop(columns=[target_column], errors="ignore")
    X = X.drop(columns=list(drop_columns), errors="ignore")
    return X, y


def get_feature_columns(X: pd.DataFrame):
    """Identify numeric and categorical feature columns from a feature DataFrame."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()
    return numeric_features, categorical_features


def build_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build the same imputation/encoding approach used in the model notebooks.

    Numeric values use median imputation. Categorical values use most-frequent
    imputation and one-hot encoding. Scaling is optional for KNN/Linear Regression.
    """
    numeric_features, categorical_features = get_feature_columns(X)

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

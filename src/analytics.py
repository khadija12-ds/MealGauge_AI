"""Dataset analytics helpers used by MealGauge AI reporting/dashboard work."""

from __future__ import annotations

import pandas as pd


def dataset_profile(data: pd.DataFrame) -> dict:
    """Return dataset dimensions, data types, and missing-value counts."""
    return {
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "dtypes": data.dtypes.astype(str).to_dict(),
        "missing_values": data.isna().sum().astype(int).to_dict(),
        "duplicate_rows": int(data.duplicated().sum()),
    }


def numeric_correlation(data: pd.DataFrame, target: str = "food_waste_kg") -> pd.DataFrame:
    """Return numeric correlations, sorted by absolute relationship to target if present."""
    numeric_data = data.select_dtypes(include=["number"])
    correlations = numeric_data.corr(numeric_only=True)
    if target in correlations.columns:
        correlations = correlations[[target]].sort_values(
            by=target, key=lambda values: values.abs(), ascending=False
        )
    return correlations


def category_summary(
    data: pd.DataFrame,
    category_column: str = "waste_category",
    target_column: str = "food_waste_kg",
) -> pd.DataFrame:
    """Summarize row counts and mean target by a categorical column."""
    if category_column not in data.columns:
        raise ValueError(f"Column '{category_column}' was not found.")

    if target_column in data.columns:
        return (
            data.groupby(category_column, dropna=False)[target_column]
            .agg(["count", "mean", "median"])
            .reset_index()
        )

    return (
        data[category_column]
        .value_counts(dropna=False)
        .rename_axis(category_column)
        .reset_index(name="count")
    )

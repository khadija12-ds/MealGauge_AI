"""Evaluation helpers for MealGauge AI regression models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    """Calculate MAE, RMSE, and R-squared for regression predictions."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": float(mae), "RMSE": rmse, "R2 Score": float(r2)}


def compare_regression_models(models: dict, X_train, y_train, X_valid, y_valid):
    """Fit model pipelines and return a metrics table sorted by lowest RMSE."""
    rows = []
    fitted_models = {}
    validation_predictions = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_valid)
        rows.append({"Model": name, **regression_metrics(y_valid, predicted)})
        fitted_models[name] = pipeline
        validation_predictions[name] = predicted

    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return results, fitted_models, validation_predictions

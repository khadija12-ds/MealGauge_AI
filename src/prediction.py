"""Load the saved MealGauge pipeline and generate food-waste predictions."""

from pathlib import Path
import joblib
import pandas as pd


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "food_waste_model.pkl"


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Load the trained preprocessing + regression pipeline."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model was not found: {model_path}")
    return joblib.load(model_path)


def predict_food_waste(
    input_data: pd.DataFrame,
    model=None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
):
    """Predict food_waste_kg for one or more rows in a DataFrame."""
    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a pandas DataFrame.")
    if input_data.empty:
        raise ValueError("input_data must contain at least one row.")

    if model is None:
        model = load_model(model_path)

    predictions = model.predict(input_data)
    return pd.Series(predictions, index=input_data.index, name="predicted_food_waste_kg")

# MealGauge AI — Model Documentation

## Prediction task
MealGauge AI performs supervised regression to estimate `food_waste_kg` from food-service and engineered features.

## Models compared
1. **Linear Regression** — linear regression baseline; numeric features are imputed and scaled.
2. **Decision Tree Regressor** — tree-based regression model; numeric features are imputed but not scaled.
3. **K-Nearest Neighbors (KNN) Regressor** — predicts from nearby training examples; numeric features are imputed and scaled. The notebook uses `n_neighbors=5`.

## Preprocessing and validation
- Numeric missing values: median imputation.
- Categorical missing values: most-frequent imputation.
- Categorical values: one-hot encoding with unknown categories ignored.
- Numeric scaling: applied for Linear Regression and KNN, not for Decision Tree.
- Validation split: 80% training and 20% validation, with `random_state=42`.
- The fitted preprocessing and estimator are saved together in the model pipeline so prediction-time transformations match training.

## Validation results
The following values are read from the project's `models/model_comparison.csv` file. Lower MAE/RMSE is better; higher R² is generally better.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 5.6827 | 11.5995 | 0.7374 |
| Decision Tree | 6.4949 | 14.3649 | 0.5973 |
| KNN | 8.4363 | 17.1328 | 0.4271 |

**Best result in the saved comparison:** Linear Regression has the lowest RMSE and highest R² among the three evaluated models in this comparison file.

## Feature importance analysis
Notebook 06 uses permutation importance with `n_repeats=5`, `random_state=42`, and `scoring="neg_root_mean_squared_error"`. This measures how validation performance changes when a feature is shuffled; it does not prove that a feature causes food waste. In the saved `feature_importance.csv`, the largest listed values include `month` (60.3999), `day_of_year` (59.8454), and `meals_served` (19.0378). Negative permutation-importance values can occur and should not be interpreted as causal effects.

## Saved model and analysis files
- `models/food_waste_model.pkl`: fitted preprocessing/model pipeline loaded by the FastAPI backend.
- `models/model_comparison.csv`: validation metrics for the three models.
- `models/feature_importance.csv`: permutation-importance results.
- `models/best_model_validation_predictions.csv`: saved validation predictions from the model-analysis workflow.
- `data/processed/test_predictions.csv`: predictions for the test records.

## Backend prediction behavior
The FastAPI `/predict` endpoint accepts the input fields defined by the backend, derives calendar features from the supplied date, calculates `meals_per_staff`, arranges the row using the saved model's expected feature names, and returns a non-negative prediction with the unit `kg`. The prediction is a model estimate, not a measured waste value.

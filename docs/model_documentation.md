# MealGauge AI — Model Documentation

## Prediction task
MealGauge AI performs supervised regression to estimate `food_waste_kg` from food-service features.

## Models compared
1. **Decision Tree Regressor** — tree-based regression; numeric features are imputed but not scaled.
2. **K-Nearest Neighbors (KNN) Regressor** — predicts using nearby training examples; numeric features are imputed and scaled. The notebook uses `n_neighbors=5`.
3. **Linear Regression** — estimates a linear relationship between predictors and the target; numeric features are imputed and scaled.

## Preprocessing
- Numeric missing values: median imputation.
- Categorical missing values: most-frequent imputation.
- Categorical features: one-hot encoding with unknown categories ignored.
- Numeric scaling: used for KNN and Linear Regression, not Decision Tree.
- Validation split: 80% training and 20% validation, with `random_state=42`.

## Evaluation metrics
- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** square root of mean squared error; lower is better and larger errors receive more weight.
- **R²:** proportion of target variance explained by the model; higher is generally better.

The notebook selects the model with the lowest validation RMSE. The actual winner and metric values must be read from the generated `models/model_comparison.csv`; they are not hard-coded here.

## Saved outputs
- `models/food_waste_model.pkl`: selected fitted preprocessing + regression pipeline.
- `models/model_comparison.csv`: comparison metrics for the three models.
- `data/processed/test_predictions.csv`: predictions generated for the test dataset.
- `models/feature_importance.csv`: analysis output created by Notebook 06 when its relevant cells run successfully.

## Reproducibility
The validation split uses `random_state=42`. The model and preprocessing steps are saved together in a pipeline so the same transformations are applied at prediction time.

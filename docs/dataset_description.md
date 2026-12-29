# MealGauge AI — Dataset Description

## Dataset files
- `data/raw/train.csv`: 911 records and 12 columns, including the target `food_waste_kg`.
- `data/raw/test.csv`: 911 records and 11 columns; the target is not included.
- `data/raw/submission.csv`: 911 rows with `ID` and the `food_waste_kg` submission column.
- `data/processed/train_clean.csv`: cleaned training data, 911 rows × 12 columns.
- `data/processed/test_clean.csv`: cleaned test data, 911 rows × 11 columns.
- `data/processed/train_features.csv`: feature-engineered training data, 911 rows × 18 columns.
- `data/processed/test_features.csv`: feature-engineered test data, 911 rows × 17 columns.
- `data/processed/test_predictions.csv`: 911 test-record predictions with `ID` and `food_waste_kg`.

These counts and shapes were checked against the CSV files in the supplied project archive.

## Original columns
| Column | Description |
|---|---|
| `ID` | Record identifier. |
| `date` | Date associated with the food-service record. |
| `meals_served` | Number of meals served. |
| `kitchen_staff` | Number of kitchen staff. |
| `temperature_C` | Temperature in Celsius. |
| `humidity_percent` | Humidity percentage. |
| `day_of_week` | Numeric day-of-week value. |
| `special_event` | Special-event indicator/value. |
| `past_waste_kg` | Historical food waste in kilograms. |
| `staff_experience` | Staff experience category/value. |
| `waste_category` | Waste/food category. |
| `food_waste_kg` | Regression target; present in training data, absent from test data. |

## Engineered features
The feature-engineering output adds six columns:
- `year`
- `month`
- `day`
- `day_of_year`
- `is_weekend`
- `meals_per_staff` (meals served divided by kitchen staff; the backend uses zero if kitchen staff is not positive when preparing a single prediction)

The feature-engineered training file contains the original training columns plus these six engineered columns. The test feature file has the same predictor columns but no target column.

## Missing values and cleaning
The raw training and test CSV files each contain 164 missing values in `staff_experience`; the other displayed raw columns have no missing values in the supplied files. The processed `train_clean.csv` and `test_clean.csv` files contain no missing values. The cleaning notebook outputs therefore have missing values handled before the model-training stage. The model pipeline also includes numeric median imputation and categorical most-frequent imputation as part of its preprocessing.

The cleaning/feature-engineering workflow also standardizes `waste_category` text by trimming whitespace and converting it to lowercase. The sample rows in the processed files reflect this standardization.

## Prediction target
The project uses supervised regression to estimate `food_waste_kg`. `ID` is an identifier, and `date` is used to derive calendar features rather than being passed directly as a raw date value to the trained estimator. The backend prediction endpoint recreates the date-derived features and `meals_per_staff` before calling the saved model.

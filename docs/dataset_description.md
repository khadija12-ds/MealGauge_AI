# MealGauge AI — Dataset Description

## Files
- `data/raw/train.csv`: training records, including the target.
- `data/raw/test.csv`: test records without the target.
- `data/raw/submission.csv`: submission template containing the record identifier.
- `data/processed/train_features.csv` and `data/processed/test_features.csv`: prepared feature datasets used by later stages.

## Columns
| Column | Description |
|---|---|
| `ID` | Record identifier |
| `date` | Date associated with the record |
| `meals_served` | Number of meals served |
| `kitchen_staff` | Number of kitchen staff |
| `temperature_C` | Temperature in Celsius |
| `humidity_percent` | Humidity percentage |
| `day_of_week` | Day of the week |
| `special_event` | Indicator/category for a special event |
| `past_waste_kg` | Historical food waste in kilograms |
| `staff_experience` | Staff experience feature |
| `waste_category` | Food/waste category |
| `food_waste_kg` | Target variable in the training data |

## Target and features
The supervised regression target is `food_waste_kg`. `ID` is an identifier and `date` is not used as a direct model feature in the described training workflow. Remaining columns are candidate predictors.

## Data quality and preparation
The initial inspection found 164 missing values in `staff_experience` in both train and test datasets. The model pipeline uses median imputation for numeric features, most-frequent imputation for categorical features, and one-hot encoding for categorical values. Numeric scaling is applied for KNN and Linear Regression, but not for Decision Tree.

## Notes
Values and data-quality observations should be confirmed against the current CSV files before publishing exact dataset row counts or statistical results. This document intentionally does not invent row counts.

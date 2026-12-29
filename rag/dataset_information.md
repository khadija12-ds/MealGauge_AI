
# MealGauge AI Dataset Information

## 1. Dataset Overview

MealGauge AI uses a dataset containing information about food consumption, kitchen operations, environmental conditions, and food waste.

The dataset is used for exploratory data analysis, feature engineering, machine learning training, and food waste prediction.

## 2. Dataset Files

The project contains three raw dataset files:

- train.csv
- test.csv
- submission.csv

### Training Dataset

The training dataset contains input features and the target variable `food_waste_kg`.

It is used to train and evaluate machine learning models.

### Testing Dataset

The testing dataset contains input features but does not contain the target variable.

It is used to generate food waste predictions.

### Submission Dataset

The submission file contains the ID column used in the prediction submission format.

## 3. Dataset Columns

| Column | Description |
|---|---|
| ID | Unique record identifier |
| date | Date of the record |
| meals_served | Number of meals served |
| kitchen_staff | Number of kitchen staff |
| temperature_C | Temperature in Celsius |
| humidity_percent | Humidity percentage |
| day_of_week | Day of the week |
| special_event | Indicates a special event |
| past_waste_kg | Previous food waste in kilograms |
| staff_experience | Experience level of kitchen staff |
| waste_category | Food waste category |
| food_waste_kg | Actual food waste in kilograms |

## 4. Target Variable

The target variable is:

`food_waste_kg`

It represents the amount of food waste in kilograms.

The machine learning models use the available input features to predict this numerical value.

## 5. Data Preprocessing

Data preprocessing includes:

- Checking missing values.
- Handling missing numerical and categorical values.
- Encoding categorical features.
- Scaling numerical features where required.
- Preparing training and testing data.

## 6. Feature Engineering

Feature engineering prepares useful input features for machine learning.

The project processes the available dataset columns and prepares features for model training.

The ID and date columns are excluded from the model input according to the current feature preparation workflow.

## 7. Dataset Analysis

Exploratory Data Analysis is used to understand:

- Food waste distribution.
- Relationships between dataset variables.
- Food waste patterns.
- Environmental and operational factors.
- Missing values and data quality.

## 8. Purpose

The dataset provides the foundation for MealGauge AI.

It helps the project analyze food waste patterns and develop machine learning models for food waste prediction.

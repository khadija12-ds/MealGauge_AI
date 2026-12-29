
# Machine Learning Model Information

## 1. Overview

MealGauge AI uses three regression algorithms to predict food waste in kilograms.

The models are trained and evaluated using the same dataset and training/testing split to make their performance comparable.

## 2. Decision Tree Regressor

Decision Tree Regressor is a supervised machine learning algorithm used for predicting numerical values.

It creates decision rules by splitting data into smaller groups based on feature values.

In MealGauge AI, it can learn relationships between food waste and factors such as meals served, temperature, humidity, and previous food waste.

## 3. K-Nearest Neighbors (KNN) Regressor

KNN Regressor predicts a value by looking at the nearest data points.

It uses similarities between records to estimate the target value.

Feature scaling is important for KNN because it uses distances between data points.

## 4. Linear Regression

Linear Regression is a supervised learning algorithm that models the relationship between input features and a numerical target.

It estimates food waste using a linear combination of the available features.

It provides a simple baseline for comparison with other regression models.

## 5. Model Evaluation Metrics

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

Lower MAE indicates smaller average prediction errors.

### Root Mean Squared Error (RMSE)

RMSE measures prediction errors while giving greater weight to larger errors.

Lower RMSE indicates better performance under this metric.

### R-squared (R²)

R² measures how much variation in the target variable is explained by the model.

A higher R² generally indicates a better fit.

## 6. Model Comparison

All three models are evaluated using:

- MAE
- RMSE
- R²

The model with the lowest RMSE is selected as the best model according to the project's selection criterion.

## 7. Purpose in MealGauge AI

The purpose of comparing these models is to identify an appropriate algorithm for predicting food waste.

The selected model is used in the prediction component of the MealGauge AI dashboard.

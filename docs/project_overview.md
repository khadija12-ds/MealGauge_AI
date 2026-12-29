# MealGauge AI — Project Overview

## Project purpose
MealGauge AI is a data science project for exploring food-service data and predicting food waste in kilograms. It combines data preparation, exploratory analysis, regression modelling, an interactive Streamlit dashboard, and a retrieval-augmented AI knowledge assistant.

## Objectives
- Explore patterns in food-service and food-waste data.
- Prepare data for supervised regression.
- Compare three regression algorithms using a common validation split.
- Predict the `food_waste_kg` target.
- Present dataset, model, and prediction insights in a Streamlit dashboard.
- Answer project-related questions using retrieved knowledge and an Ollama language model.

## Main components
- `notebooks/`: staged development and analysis notebooks.
- `data/raw/` and `data/processed/`: source and prepared datasets.
- `models/`: saved regression pipeline, model comparison outputs, and RAG artifacts.
- `rag/`: Markdown knowledge documents used as additional RAG source material.
- `backend/`: FastAPI service for the AI assistant.
- `frontend/`: Streamlit dashboard.
- `src/`: reusable Python helper modules for preprocessing, prediction, evaluation, and analytics.

## Technology
Python, Pandas, NumPy, scikit-learn, Joblib, Matplotlib, Seaborn, Plotly, Jupyter, Streamlit, FastAPI, Requests, and Ollama.

## Project status note
The notebooks and application are the current execution workflow. The helper modules in `src/` are reusable code prepared for consolidation and should not be described as integrated into the notebooks or dashboard unless imports are added and tested.

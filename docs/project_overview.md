# MealGauge AI — Project Overview

## Project purpose
MealGauge AI is a food-waste analysis and prediction project. It uses food-service records to explore patterns and estimate `food_waste_kg` with supervised regression. The application combines a React dashboard, a FastAPI backend, a saved scikit-learn model, and a TF-IDF-based project knowledge retrieval feature.

## Main objectives
- Inspect and prepare food-service data for analysis.
- Explore relationships and patterns in the dataset.
- Engineer date-related and operational features.
- Compare regression models and select a model using validation results.
- Display dataset, analytics, model, and prediction information in a web dashboard.
- Retrieve relevant MealGauge project information for user questions.

## Current application features
The React interface contains seven workspaces:
1. Executive Overview
2. Dataset Explorer
3. Analytics Studio
4. Model Intelligence
5. Prediction Studio
6. AI Knowledge Assistant
7. System & Project

The frontend communicates with FastAPI through `frontend/src/services.js`. The service uses `VITE_API_URL` when configured and otherwise uses `http://127.0.0.1:8000` for local development.

## Main project folders
- `data/raw/`: original training, test, and submission CSV files.
- `data/processed/`: cleaned datasets, feature-engineered datasets, and test predictions.
- `notebooks/`: development and data-science workflow records.
- `models/`: saved regression pipeline, evaluation results, feature-importance results, and RAG artifacts.
- `rag/`: Markdown knowledge files for the project.
- `src/`: reusable Python helper modules for preprocessing, evaluation, prediction, and analytics.
- `backend/`: FastAPI application.
- `frontend/`: React + Vite application.
- `docs/`: project documentation.

## Technology stack
- Python, Pandas, NumPy
- scikit-learn and Joblib
- Matplotlib, Seaborn, and Plotly for analysis/visualization work
- FastAPI and Uvicorn for the API
- React, Vite, Recharts, and Lucide React for the web interface
- TF-IDF and cosine similarity for knowledge retrieval
- Jupyter Notebook for the development workflow
- Ollama is an optional local text-generation integration; retrieval fallback is available when Ollama generation is unavailable.

## Current project boundary
The live application workflow is React + FastAPI. The old Streamlit dashboard instructions are not the current frontend workflow. The backend can use Ollama if the package and local Ollama service/model are available, but a hosted Render backend should not be assumed to have access to a developer's local Ollama service. Without successful Ollama generation, `/ask` returns retrieved knowledge-base notes rather than a generated LLM explanation.

The `src/` modules are present as reusable helper code. The inspected FastAPI and React application files do not import these helper modules directly, so they are documented as project utilities rather than claimed as integrated application modules.

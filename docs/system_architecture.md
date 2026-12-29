# MealGauge AI — System Architecture

## 1. Data and machine-learning workflow
1. Raw training, test, and submission CSV files are stored in `data/raw/`.
2. Earlier notebooks inspect, clean, explore, and prepare the data.
3. The target variable for regression is `food_waste_kg`.
4. Notebook 05 compares Decision Tree Regressor, KNN Regressor, and Linear Regression using a shared validation split.
5. The selected pipeline is saved as `models/food_waste_model.pkl`; model comparison and test predictions are saved as CSV outputs.
6. Notebook 06 performs additional model analysis and saves analysis outputs such as feature importance.

## 2. Dashboard workflow
- Streamlit provides the user interface in `frontend/app.py`.
- The dashboard reads prepared data and saved model artifacts for data exploration, charts, and prediction.
- Plotly is used for interactive visualizations.
- The dashboard sends AI-assistant questions to the FastAPI service.

## 3. AI Knowledge Assistant workflow
1. Notebook 07 builds TF-IDF document representations and saves `models/rag_documents.pkl` and `models/rag_vectorizer.pkl`.
2. The RAG document collection includes dataset-derived text. The Markdown files in `rag/` are intended to be added to this collection when Notebook 07 is updated and rerun.
3. Notebook 08 loads the saved RAG artifacts, retrieves relevant context using cosine similarity, and sends the context with the question to the local Ollama model `llama3.2:1b`.
4. Notebook 09 creates `backend/main.py`, exposing `/`, `/health`, and `/ask` endpoints.
5. The Streamlit AI Knowledge Assistant communicates with the backend through its local API.

## 4. Local services
- Ollama local service: normally available at `http://localhost:11434`.
- FastAPI: `http://127.0.0.1:8000`.
- Streamlit: normally `http://localhost:8501`.

## 5. Important integration distinction
The `src/` modules are reusable helper implementations. The current notebooks, backend, and dashboard should continue to be treated as the active application workflow until those components are deliberately refactored to import the `src` modules and the refactor is tested.

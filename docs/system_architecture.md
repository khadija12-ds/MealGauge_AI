# MealGauge AI — System Architecture

## 1. Overall architecture
MealGauge AI has a React + Vite frontend and a FastAPI backend. The frontend requests data and actions from the backend through `frontend/src/services.js`. The backend loads prepared CSV data, saved model artifacts, and RAG artifacts from the project folders when the API process starts.

```text
Browser
  |
  v
React + Vite frontend (frontend/)
  |  GET /health, GET /dashboard
  |  POST /predict, POST /ask
  v
FastAPI backend (backend/main.py)
  |-- processed CSV files (data/processed/)
  |-- saved regression pipeline (models/food_waste_model.pkl)
  |-- model results (models/*.csv)
  |-- TF-IDF RAG artifacts (models/rag_documents.pkl, models/rag_vectorizer.pkl)
  `-- optional local Ollama generation
```

## 2. Data and model workflow
1. Raw training, test, and submission files are stored in `data/raw/`.
2. Data-science notebooks prepare cleaned data and engineered features in `data/processed/`.
3. Feature engineering adds `year`, `month`, `day`, `day_of_year`, `is_weekend`, and `meals_per_staff`.
4. The model-training workflow compares Linear Regression, Decision Tree Regressor, and K-Nearest Neighbors (KNN) Regressor.
5. The selected fitted preprocessing/model pipeline is saved as `models/food_waste_model.pkl`.
6. Model comparison, feature-importance, validation-prediction, and test-prediction outputs are stored as CSV files.

## 3. FastAPI endpoints
- `GET /`: basic API welcome response and link to API documentation.
- `GET /health`: reports API/model/RAG and optional Ollama package status.
- `GET /dashboard`: returns dataset rows and profile information, summary values, model metrics, feature importance, correlations, prediction fields/defaults, and component availability.
- `POST /predict`: accepts a JSON object containing `features`, prepares model input (including date-derived features and `meals_per_staff`), and returns a food-waste estimate in kilograms.
- `POST /ask`: accepts a question, retrieves relevant documents from the TF-IDF index using cosine similarity, and attempts Ollama generation when the Python package is installed and the Ollama service responds. Otherwise, it returns retrieved context as a fallback.

## 4. React frontend
The React application has seven workspaces: Executive Overview, Dataset Explorer, Analytics Studio, Model Intelligence, Prediction Studio, AI Knowledge Assistant, and System & Project. The frontend API functions are defined in `frontend/src/services.js`. The API base URL is read from `VITE_API_URL`; local development falls back to `http://127.0.0.1:8000`.

## 5. RAG retrieval and answer generation
Notebook 07 creates the saved document collection and TF-IDF vectorizer. At backend startup, `backend/main.py` loads these artifacts and transforms the documents into vectors. For a question, the backend vectorizes the query, calculates cosine similarity, and selects up to five matching documents with positive scores. If Ollama is available and responds, the backend sends the retrieved context to the configured model (default name in code: `llama3.2:1b`). If not, it returns a clearly labelled retrieved-context fallback. Retrieval and generated answers are therefore distinct capabilities.

## 6. Deployment architecture
- **Backend:** Render Web Service, with the repository root as the service root. Build command: `pip install -r requirements.txt`. Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`.
- **Frontend:** Render Static Site, with `frontend` as the root directory. Build command: `npm install && npm run build`. Publish directory: `dist`. Set `VITE_API_URL` to the deployed backend URL.
- **CORS:** the backend reads `FRONTEND_URL` (comma-separated origins) and also permits localhost development origins. Its code additionally allows `https://*.onrender.com` origins.

A successful API response does not by itself prove that every browser workspace works. The deployed frontend should be tested in a browser, including refresh, prediction, and assistant requests.

## 7. Integration boundary
The `src/` helper modules are present in the repository, but the inspected `backend/main.py` and React service files implement their own current application workflow and do not directly import those helper modules. Do not assume that editing a helper module changes the running app unless it is explicitly imported and tested.

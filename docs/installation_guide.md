# MealGauge AI — Installation and Deployment Guide

## 1. Project requirements
- Python installed (use a version compatible with the packages in `requirements.txt`).
- Node.js LTS and npm for the React frontend.
- The project repository, including the required processed CSV files and saved model/RAG artifacts.

The backend loads these files when it starts. In particular, `data/processed/train_clean.csv`, `models/food_waste_model.pkl`, and the model/RAG result files should be present at their expected paths.

## 2. Install Python dependencies
From the repository root:

```bash
python -m pip install -r requirements.txt
```

The current `requirements.txt` also contains notebook, visualization, Streamlit, and optional Ollama packages from the broader development environment. The current web interface is React, not Streamlit. Ollama generation is optional for the backend; if it is unavailable, the RAG endpoint can return retrieved context instead.

## 3. Run the FastAPI backend locally
From the repository root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Keep this terminal open. Check:
- API root: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/health`
- Interactive API documentation: `http://127.0.0.1:8000/docs`

## 4. Run the React frontend locally
Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local Vite address printed in the terminal (normally `http://localhost:5173`). The frontend uses `VITE_API_URL` if configured; otherwise, it calls `http://127.0.0.1:8000`.

For a production build, run from `frontend/`:

```bash
npm run build
```

Vite creates the production output in `frontend/dist/`.

## 5. Render deployment
Deploy the backend and frontend as two separate Render services.

### FastAPI backend — Web Service
- Root Directory: repository root (leave blank if Render uses the repository root by default).
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- Environment Variable: `FRONTEND_URL` = the deployed React Static Site URL.

### React frontend — Static Site
- Root Directory: `frontend`
- Build Command: `npm install && npm run build`
- Publish Directory: `dist`
- Environment Variable: `VITE_API_URL` = the public URL of the deployed FastAPI backend.

Recommended order:
1. Deploy the FastAPI Web Service.
2. Deploy the React Static Site and set `VITE_API_URL` to the backend URL.
3. Add/update `FRONTEND_URL` on the backend with the exact frontend URL, then redeploy the backend if needed.
4. Test the public `/health`, `/dashboard`, `/predict`, and `/ask` endpoints and the full frontend in a browser.

## 6. RAG assistant note
The backend loads `models/rag_documents.pkl` and `models/rag_vectorizer.pkl` for TF-IDF retrieval. It attempts local Ollama generation only when the Ollama Python package is available and the Ollama service/model responds. A Render service does not automatically have access to Ollama running on a personal computer. If no reachable Ollama service is configured, `/ask` returns retrieved project notes; this is retrieval fallback, not a generated LLM answer.

## 7. Troubleshooting
- **Backend fails at startup:** check that the required processed CSV files and `models/food_waste_model.pkl` exist in the repository at the paths expected by `backend/main.py`.
- **Frontend cannot reach backend:** check that the backend is running and `VITE_API_URL` contains the correct backend URL; rebuild/redeploy the frontend after changing the variable.
- **CORS error:** set `FRONTEND_URL` to the exact deployed frontend URL and redeploy the backend.
- **Prediction fails:** check the saved model artifact and confirm the backend's engineered input features match the model's expected features.
- **Assistant returns retrieved notes:** this is the designed fallback when Ollama generation is unavailable; it does not indicate that a hosted language model is connected.
- **Port 8000 is already in use locally:** stop the earlier Uvicorn process before starting another one.

## 8. Notebook execution
The notebooks document the data-science development process. Running the React + FastAPI application does not require rerunning the notebooks each time. Use the already-generated processed data and model/RAG artifacts. Rerun a notebook only when intentionally repeating or changing that development stage.

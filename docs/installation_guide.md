# MealGauge AI — Installation and Run Guide

## Requirements
- Python installed on the computer.
- The project folder with its `data/`, `models/`, `notebooks/`, `backend/`, and `frontend/` directories.
- Ollama desktop/service installed for the local AI assistant.
- The local Ollama model `llama3.2:1b` available.

## Python packages
From the project root, install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run order
1. Open the project in VS Code.
2. Run the required notebooks in order. Run Notebook 07 before Notebook 08 or Notebook 09.
3. Make sure Ollama is running and `llama3.2:1b` is available.
4. Open a terminal at the project root and start FastAPI:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

5. Keep that terminal running. Open a second terminal at the project root and start Streamlit:

```bash
python -m streamlit run frontend/app.py
```

## Local addresses
- Dashboard: `http://localhost:8501`
- FastAPI health: `http://127.0.0.1:8000/health`
- FastAPI API documentation: `http://127.0.0.1:8000/docs`

## Troubleshooting
- If the AI assistant cannot answer, check that Ollama is running, the model is available, and FastAPI is still running.
- If the backend reports missing RAG files, run Notebook 07 successfully before starting FastAPI.
- If a Python import fails, confirm that the same Python environment is used by Jupyter and the terminal.

## Privacy and deployment
The described `llama3.2:1b` workflow uses the local Ollama service. A local dashboard/backend is not automatically public. Public deployment requires a separate hosting and model-access configuration; do not assume a hosted app can access Ollama running on a personal computer.

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------
# Paths and saved project assets
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_CLEAN_PATH = DATA_DIR / "train_clean.csv"
TEST_CLEAN_PATH = DATA_DIR / "test_clean.csv"
TRAIN_FEATURES_PATH = DATA_DIR / "train_features.csv"
TEST_FEATURES_PATH = DATA_DIR / "test_features.csv"
TEST_PREDICTIONS_PATH = DATA_DIR / "test_predictions.csv"

MODEL_PATH = MODEL_DIR / "food_waste_model.pkl"
METRICS_PATH = MODEL_DIR / "model_comparison.csv"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"
VALIDATION_PATH = MODEL_DIR / "best_model_validation_predictions.csv"
RAG_DOCUMENTS_PATH = MODEL_DIR / "rag_documents.pkl"
RAG_VECTORIZER_PATH = MODEL_DIR / "rag_vectorizer.pkl"

# Ollama is optional. It is usually available on the developer's computer,
# but it is not automatically installed or hosted with a Render Web Service.
try:
    import ollama  # type: ignore
except ImportError:
    ollama = None


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_optional_joblib(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return joblib.load(path)


# Load project assets once when the API starts.
train = load_csv(TRAIN_CLEAN_PATH)
test = load_csv(TEST_CLEAN_PATH)
train_features = load_csv(TRAIN_FEATURES_PATH)
test_features = load_csv(TEST_FEATURES_PATH)
test_predictions = load_csv(TEST_PREDICTIONS_PATH)

model = load_optional_joblib(MODEL_PATH)
metrics_df = load_csv(METRICS_PATH)
importance_df = load_csv(IMPORTANCE_PATH)
validation_df = load_csv(VALIDATION_PATH)

documents = load_optional_joblib(RAG_DOCUMENTS_PATH, default=[])
vectorizer = load_optional_joblib(RAG_VECTORIZER_PATH)
document_vectors = (
    vectorizer.transform(documents)
    if vectorizer is not None and documents
    else None
)

if train.empty:
    raise RuntimeError(f"Training data not found: {TRAIN_CLEAN_PATH}")
if model is None:
    raise RuntimeError(f"Trained model not found: {MODEL_PATH}")


# ---------------------------------------------------------------------
# FastAPI application and CORS
# ---------------------------------------------------------------------
app = FastAPI(
    title="MealGauge AI API",
    description="Dashboard, food-waste prediction, and project RAG API.",
    version="4.0.0",
)

frontend_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_URL", "").split(",")
    if origin.strip()
]
frontend_origins.extend(
    [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=frontend_origins,
    allow_origin_regex=r"https://.*\.onrender\.com",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(default_factory=dict)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


# ---------------------------------------------------------------------
# Helpers for JSON-safe dashboard data
# ---------------------------------------------------------------------
def records_for_json(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    safe = frame.copy()
    safe = safe.replace({np.nan: None})
    safe = safe.astype(object).where(pd.notna(safe), None)
    return safe.to_dict(orient="records")


def numeric_value(value: Any, fallback: float = 0.0) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else fallback
    except (TypeError, ValueError):
        return fallback


def get_prediction_defaults() -> dict[str, Any]:
    defaults: dict[str, Any] = {}

    defaults["date"] = (
        pd.to_datetime(train["date"], errors="coerce").dropna().median().date().isoformat()
        if "date" in train.columns and pd.to_datetime(train["date"], errors="coerce").notna().any()
        else "2023-04-23"
    )

    for column in [
        "meals_served",
        "kitchen_staff",
        "temperature_C",
        "humidity_percent",
        "special_event",
        "past_waste_kg",
    ]:
        if column in train.columns:
            median = pd.to_numeric(train[column], errors="coerce").median()
            defaults[column] = numeric_value(median)

    for column in ["staff_experience", "waste_category"]:
        if column in train.columns:
            modes = train[column].dropna().mode()
            defaults[column] = str(modes.iloc[0]) if not modes.empty else ""

    return defaults


PREDICTION_FIELDS = [
    {"name": "date", "label": "Date (YYYY-MM-DD)", "type": "text"},
    {"name": "meals_served", "label": "Meals Served", "type": "number"},
    {"name": "kitchen_staff", "label": "Kitchen Staff", "type": "number"},
    {"name": "temperature_C", "label": "Temperature (°C)", "type": "number"},
    {"name": "humidity_percent", "label": "Humidity (%)", "type": "number"},
    {"name": "special_event", "label": "Special Event (0 = No, 1 = Yes)", "type": "number"},
    {"name": "past_waste_kg", "label": "Past Food Waste (kg)", "type": "number"},
    {"name": "staff_experience", "label": "Staff Experience", "type": "text"},
    {"name": "waste_category", "label": "Waste Category", "type": "text"},
]


# ---------------------------------------------------------------------
# Dashboard endpoint
# ---------------------------------------------------------------------
@app.get("/")
def home():
    return {"message": "MealGauge AI API is running", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "running",
        "model_loaded": model is not None,
        "rag_documents_loaded": len(documents),
        "rag_retrieval_available": document_vectors is not None,
        "ollama_package_available": ollama is not None,
        "ollama_model": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
    }


@app.get("/dashboard")
def get_dashboard():
    columns = train.columns.tolist()
    numeric_columns = train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column
        for column in train.select_dtypes(exclude=[np.number]).columns.tolist()
        if column != "date"
    ]

    target_values = (
        pd.to_numeric(train["food_waste_kg"], errors="coerce").dropna()
        if "food_waste_kg" in train.columns
        else pd.Series(dtype=float)
    )

    best_model = None
    best_rmse = None
    best_r2 = None
    if not metrics_df.empty and {"Model", "RMSE"}.issubset(metrics_df.columns):
        valid_metrics = metrics_df.copy()
        valid_metrics["RMSE"] = pd.to_numeric(valid_metrics["RMSE"], errors="coerce")
        valid_metrics = valid_metrics.dropna(subset=["RMSE"])
        if not valid_metrics.empty:
            best_row = valid_metrics.loc[valid_metrics["RMSE"].idxmin()]
            best_model = str(best_row["Model"])
            best_rmse = numeric_value(best_row["RMSE"])
            if "R2 Score" in best_row.index:
                best_r2 = numeric_value(best_row["R2 Score"], fallback=None)

    summary = {
        "rows": int(len(train)),
        "features": int(len([c for c in columns if c not in ["ID", "date", "food_waste_kg"]])),
        "average_waste": numeric_value(target_values.mean(), fallback=None),
        "total_waste": numeric_value(target_values.sum(), fallback=None),
        "duplicates": int(train.duplicated().sum()),
        "best_model": best_model,
        "best_rmse": best_rmse,
        "best_r2": best_r2,
    }

    numeric_frame = train.select_dtypes(include=[np.number])
    correlations = numeric_frame.corr(numeric_only=True).round(3)
    correlation_columns = correlations.columns.tolist()

    missing = train.isna().sum().astype(int).to_dict()
    non_null = train.notna().sum().astype(int).to_dict()
    unique = train.nunique(dropna=True).astype(int).to_dict()
    dtypes = {column: str(dtype) for column, dtype in train.dtypes.items()}

    components = [
        {"component": "Processed training data", "available": not train.empty,
         "status": f"{len(train)} records loaded" if not train.empty else "Missing"},
        {"component": "Processed test data", "available": not test.empty,
         "status": f"{len(test)} records loaded" if not test.empty else "Missing"},
        {"component": "Trained ML model", "available": model is not None,
         "status": "Loaded" if model is not None else "Missing"},
        {"component": "RAG retrieval index", "available": document_vectors is not None,
         "status": f"{len(documents)} documents loaded" if document_vectors is not None else "Unavailable"},
        {"component": "Ollama text generation", "available": ollama is not None,
         "status": "Package available (model server still needs to be running)" if ollama is not None
                   else "Optional; retrieval fallback is enabled"},
    ]

    return {
        "summary": summary,
        "columns": columns,
        "dtypes": dtypes,
        "non_null": non_null,
        "missing": missing,
        "unique": unique,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "train": records_for_json(train),
        "test": records_for_json(test),
        "test_columns": test.columns.tolist(),
        "test_predictions": records_for_json(test_predictions),
        "metrics": records_for_json(metrics_df),
        "feature_importance": records_for_json(importance_df),
        "validation": records_for_json(validation_df),
        "correlations": records_for_json(correlations.reset_index(names="Feature")),
        "correlation_columns": ["Feature"] + correlation_columns,
        "prediction_fields": PREDICTION_FIELDS,
        "prediction_defaults": get_prediction_defaults(),
        "components": components,
    }


# ---------------------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------------------
def make_model_input(features: dict[str, Any]) -> pd.DataFrame:
    defaults = get_prediction_defaults()
    values = {**defaults, **features}

    try:
        prediction_date = pd.to_datetime(values["date"], errors="raise")
    except Exception as error:
        raise HTTPException(
            status_code=422,
            detail="Please enter a valid date in YYYY-MM-DD format.",
        ) from error

    meals_served = numeric_value(values.get("meals_served"), defaults["meals_served"])
    kitchen_staff = numeric_value(values.get("kitchen_staff"), defaults["kitchen_staff"])

    row = {
        "meals_served": meals_served,
        "kitchen_staff": kitchen_staff,
        "temperature_C": numeric_value(values.get("temperature_C"), defaults["temperature_C"]),
        "humidity_percent": numeric_value(values.get("humidity_percent"), defaults["humidity_percent"]),
        "day_of_week": int(prediction_date.dayofweek),
        "special_event": numeric_value(values.get("special_event"), defaults["special_event"]),
        "past_waste_kg": numeric_value(values.get("past_waste_kg"), defaults["past_waste_kg"]),
        "staff_experience": str(values.get("staff_experience", defaults["staff_experience"])),
        "waste_category": str(values.get("waste_category", defaults["waste_category"])),
        "year": int(prediction_date.year),
        "month": int(prediction_date.month),
        "day": int(prediction_date.day),
        "day_of_year": int(prediction_date.dayofyear),
        "is_weekend": int(prediction_date.dayofweek >= 5),
        "meals_per_staff": meals_served / kitchen_staff if kitchen_staff > 0 else 0.0,
    }

    expected_features = list(getattr(model, "feature_names_in_", row.keys()))
    missing_features = [column for column in expected_features if column not in row]
    if missing_features:
        raise HTTPException(
            status_code=500,
            detail=f"Model input configuration is missing features: {missing_features}",
        )

    return pd.DataFrame([[row[column] for column in expected_features]], columns=expected_features)


@app.post("/predict")
def predict_waste(request: PredictionRequest):
    try:
        model_input = make_model_input(request.features)
        prediction = float(model.predict(model_input)[0])
        if not np.isfinite(prediction):
            raise ValueError("The model returned a non-finite prediction.")
        return {
            "prediction": max(0.0, prediction),
            "unit": "kg",
            "model": "food_waste_model.pkl",
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {type(error).__name__}: {error}",
        ) from error


# ---------------------------------------------------------------------
# RAG assistant endpoint
# ---------------------------------------------------------------------
def retrieve_context(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    if vectorizer is None or document_vectors is None or not documents:
        return []

    question_vector = vectorizer.transform([question.strip()])
    scores = cosine_similarity(question_vector, document_vectors).flatten()
    indices = scores.argsort()[::-1][:top_k]
    return [
        {"document": str(documents[index]), "score": float(scores[index])}
        for index in indices
        if scores[index] > 0
    ]


def retrieval_fallback(results: list[dict[str, Any]]) -> str:
    if not results:
        return (
            "I could not find matching information in the MealGauge knowledge base. "
            "Try asking about the dataset, columns, cleaning, feature engineering, "
            "models, predictions, or project workflow."
        )

    parts = [
        "I found these relevant notes in the MealGauge project knowledge base. "
        "A hosted language model is not connected, so this is retrieved context rather than a generated explanation:"
    ]
    for index, item in enumerate(results, start=1):
        excerpt = item["document"].strip().replace("\x00", "")
        if len(excerpt) > 900:
            excerpt = excerpt[:900].rsplit(" ", 1)[0] + "…"
        parts.append(f"\n\n{index}. {excerpt}")
    return "".join(parts)


def generate_answer(question: str) -> str:
    results = retrieve_context(question)
    if not results:
        return retrieval_fallback(results)

    context = "\n\n".join(
        f"[Source {index}] {item['document']}"
        for index, item in enumerate(results, start=1)
    )
    if ollama is not None:
        prompt = (
            "You are MealGauge AI, the project knowledge assistant for a university "
            "food-waste prediction system. Answer clearly using only the supplied "
            "MealGauge context. Do not invent data, scores, correlations, or conclusions. "
            "If the context is insufficient, say what is missing.\n\n"
            f"MEALGAUGE PROJECT CONTEXT:\n{context}\n\n"
            f"USER QUESTION:\n{question}\n\nANSWER:"
        )
        try:
            response = ollama.chat(
                model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1, "num_predict": 450},
            )
            return response["message"]["content"]
        except Exception:
            # Cloud deployment may not have an Ollama server. Keep RAG retrieval usable.
            pass

    return retrieval_fallback(results)


@app.post("/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")
    return {"question": question, "answer": generate_answer(question)}

from pathlib import Path
import pickle
import ollama
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
with open(MODEL_DIR / "rag_documents.pkl", "rb") as f:
    documents = pickle.load(f)
with open(MODEL_DIR / "rag_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
document_vectors = vectorizer.transform(documents)
OLLAMA_MODEL = "llama3.2:1b"

app = FastAPI(title="MealGauge AI Knowledge API",
              description="Project-aware RAG assistant using TF-IDF and local Ollama",
              version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"]
)

class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

def retrieve_context(question: str, top_k: int = 7):
    q_vector = vectorizer.transform([question.strip()])
    scores = cosine_similarity(q_vector, document_vectors).flatten()
    indices = scores.argsort()[::-1][:top_k]
    return [{"document": documents[i], "score": float(scores[i])}
            for i in indices if scores[i] > 0]

def generate_answer(question: str):
    results = retrieve_context(question)
    if not results:
        return ("I could not retrieve matching MealGauge information. "
                "Try asking about the dataset, columns, missing values, EDA, models, prediction, RAG, Ollama, or FastAPI.")
    context = "\n\n".join(
        f"[Source {i}] score={item['score']:.3f}: {item['document']}"
        for i, item in enumerate(results, start=1)
    )
    prompt = (
        "You are MealGauge AI, the project knowledge assistant for a university food-waste prediction system.\n"
        "Answer clearly and directly using the supplied MealGauge context as the source of truth.\n"
        "For dataset questions, list exact field names and explain their meanings.\n"
        "Distinguish input features, identifiers, and the target variable.\n"
        "For statistics or model scores, use only values present in the context.\n"
        "Do not invent data, scores, correlations, or conclusions.\n"
        "If context is insufficient, say exactly what is missing.\n\n"
        f"MEALGAUGE PROJECT CONTEXT:\n{context}\n\n"
        f"USER QUESTION:\n{question}\n\nANSWER:"
    )
    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1, "num_predict": 450}
        )
        return response["message"]["content"]
    except Exception as error:
        raise RuntimeError(f"Ollama request failed: {error}") from error

@app.get("/")
def home():
    return {"message": "MealGauge AI Knowledge API is running"}

@app.get("/health")
def health():
    return {"status": "running", "retrieval_documents_loaded": len(documents),
            "ollama_model": OLLAMA_MODEL}

@app.post("/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")
    try:
        return {"question": question, "answer": generate_answer(question)}
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


# MealGauge AI
### Smart Food Waste and Demand Prediction System

MealGauge AI is a machine learning-based project designed to analyze food consumption patterns and predict food waste. It combines data analysis, machine learning, and an AI-powered knowledge assistant to support better food management decisions.

## Project Objectives

- Analyze food consumption and waste patterns.
- Predict food waste using machine learning.
- Compare different regression models.
- Explore important factors affecting food waste.
- Provide an interactive dashboard for data visualization.
- Answer project-related questions through an AI Knowledge Assistant.

## Key Features

1. Dataset exploration and preprocessing.
2. Exploratory Data Analysis (EDA).
3. Feature engineering.
4. Comparison of three machine learning models:
   - Decision Tree Regressor
   - K-Nearest Neighbors (KNN)
   - Linear Regression
5. Model evaluation using MAE, RMSE, and R².
6. Retrieval-Augmented Generation (RAG) based AI assistant.
7. FastAPI backend.
8. Interactive Streamlit dashboard.
9. Data visualization and prediction interface.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Streamlit
- FastAPI
- Ollama
- TF-IDF and Cosine Similarity
- Jupyter Notebook

## Project Structure

```text
MealGauge_AI/
│
├── backend/
├── data/
│   ├── raw/
│   └── processed/
├── frontend/
├── models/
├── notebooks/
├── rag/
├── docs/
├── .gitignore
├── README.md
└── requirements.txt
└── start_mealgauge.bat

```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/khadija12-ds/MealGauge_AI.git
cd MealGauge_AI
```

### 2. Install Python Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Install Ollama

Download and install Ollama from:

https://ollama.com/download

### 4. Download the AI Model

```bash
ollama pull llama3.2:1b
```

Make sure Ollama is running before starting the application.

## Run the Application (method I)

### 1. Start the FastAPI Backend

Open the first terminal in the project directory:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 2. Start the Streamlit Dashboard

Open a second terminal in the same project directory:

```bash
python -m streamlit run frontend/app.py
```

The dashboard will open in your browser.
## Run the Application (method II)

 we can use file "start_mealguage.bat" which can automatically run this application when we run that file.

## Machine Learning Models

The project compares three regression algorithms:

- Decision Tree Regressor
- KNN Regressor
- Linear Regression

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## AI Knowledge Assistant

MealGauge AI includes a Retrieval-Augmented Generation (RAG) based assistant. It retrieves relevant information and uses the locally running Ollama model to generate answers.

## Dashboard Sections

- Executive Overview
- Dataset Explorer
- Analytics Studio
- Model Intelligence
- Prediction Studio
- AI Knowledge Assistant
- System & Project

## Important Notes

- The Ollama model is installed separately and is not included in requirements.txt.
- The AI assistant requires Ollama and the selected model to be available locally.
- The backend and dashboard must run in separate terminals.
- Required project datasets and generated model files must be available in their expected folders.
- last file is for start application, when we run that file application will open in browser also connect with backend.

## Author

**Khadija Mustafa**

Data Science Student

## Project Status

Developed as a Data Science project combining machine learning, data analytics, and AI integration.

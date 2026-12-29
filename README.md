
# MealGauge AI
### Smart Food Waste and Demand Prediction System

MealGauge AI is a machine learning-based project designed to analyze food consumption patterns and predict food waste. It combines data science, machine learning, data visualization, and a RAG-based knowledge assistant to support better food management decisions.

## Project Objectives

- Analyze food consumption and waste patterns.
- Predict food waste using machine learning.
- Compare different regression models.
- Identify important factors affecting food waste.
- Provide an interactive web dashboard for data visualization.
- Provide a knowledge assistant for project-related questions.

## Key Features

1. Dataset inspection and preprocessing.
2. Exploratory Data Analysis (EDA).
3. Feature engineering.
4. Training and comparison of three machine learning models:
   - Decision Tree Regressor
   - K-Nearest Neighbors (KNN)
   - Linear Regression
5. Model evaluation using MAE, RMSE, and R².
6. RAG-based knowledge retrieval using TF-IDF and Cosine Similarity.
7. FastAPI backend for API services.
8. React-based interactive dashboard.
9. Food waste prediction interface.
10. Interactive charts and data analytics.
11. Frontend and backend deployment using Render.

## Technologies Used

### Data Science and Machine Learning
- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Joblib

### Data Visualization
- Matplotlib
- Seaborn
- Plotly
- Recharts

### Backend
- FastAPI
- Uvicorn
- REST API

### Frontend
- React
- JavaScript
- Vite
- CSS
- Lucide React

### AI and Information Retrieval
- Retrieval-Augmented Generation (RAG)
- TF-IDF Vectorization
- Cosine Similarity

### Development and Deployment
- Jupyter Notebook
- Git and GitHub
- Render

## Project Structure

```text
MealGauge_AI/
│
├── backend/
│   └── main.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── main.jsx
│   │   └── services.js
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── models/
│
├── notebooks/
│   ├── 01–07: Data Science and RAG Development
│
├── rag/
│
├── docs/
│
├── src/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/khadija12-ds/MealGauge_AI.git
cd MealGauge_AI
```

### 2. Install Python Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Install Frontend Dependencies

```bash
cd frontend
npm install
```

## Run the Application Locally

### 1. Start the FastAPI Backend

Open a terminal in the project root directory:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Backend API documentation:

http://127.0.0.1:8000/docs

### 2. Start the React Frontend

Open another terminal:

```bash
cd frontend
npm run dev
```

Open the local URL displayed in the terminal.

## Machine Learning Models

MealGauge AI compares three regression algorithms:

- Decision Tree Regressor
- K-Nearest Neighbors Regressor
- Linear Regression

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

The saved machine learning model and processed data files are used by the backend for predictions and analytics.

## AI Knowledge Assistant

MealGauge AI includes a Retrieval-Augmented Generation (RAG) based knowledge assistant.

The retrieval system uses:

- TF-IDF Vectorization
- Cosine Similarity
- Project-related documents and knowledge

It retrieves relevant information from the project's knowledge base. Answer generation depends on the language-model service configured for the application.

## Dashboard Sections

- Executive Overview
- Dataset Explorer
- Analytics Studio
- Model Intelligence 
- Prediction Studio
- AI Knowledge Assistant
- System & Project

## Deployment

The application is designed to be deployed using Render as two separate services.

### Frontend Deployment

- Service Type: Static Site
- Root Directory: `frontend`
- Build Command: `npm install && npm run build`
- Publish Directory: `dist`
- Environment Variable: `VITE_API_URL`

The `VITE_API_URL` variable should contain the deployed FastAPI backend URL.

### Backend Deployment

- Service Type: Web Service
- Root Directory: Project root
- Build Command:

```bash
pip install -r requirements.txt
```

- Start Command:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

The backend provides API services to the React frontend.
## For running application

When we run "start_mealgauge.bat" file, application run automatically because it contain two services those are discussed as above.

## Important Notes

- Notebooks 01–07 contain the data science, model development, and RAG preparation work.
- Saved datasets and model artifacts must be available in their expected directories.
- The frontend and backend run as separate services.
- The backend must provide the API endpoints required by the frontend.
- The AI assistant requires a configured answer-generation service if generated responses are expected.

## Author

**Khadija Mustafa**

Data Science Student

## Project Status

MealGauge AI is developed as a Data Science project combining machine learning, data analytics, RAG-based information retrieval, and full-stack web application development.

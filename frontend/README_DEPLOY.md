# MealGauge AI React frontend

This folder replaces the old Streamlit `frontend` only after the new frontend and matching API are tested.

## Run locally
1. Install Node.js (LTS).
2. From this folder run `npm install`.
3. Start FastAPI separately at `http://127.0.0.1:8000`.
4. Run `npm run dev` and open the Vite URL shown in the terminal.

## Render Static Site
- Root Directory: `frontend`
- Build Command: `npm install && npm run build`
- Publish Directory: `dist`
- Environment Variable: `VITE_API_URL` = your deployed FastAPI service URL.

## Backend API contract
This UI expects:
- `GET /health`
- `GET /dashboard`
- `POST /predict` with `{ "features": { ... } }`
- `POST /ask` with `{ "question": "..." }`

The currently supplied `backend/main.py` only implements `/`, `/health`, and `/ask`. It does not yet implement `/dashboard` or `/predict`, and its CORS allow-list only permits local Streamlit origins. The backend must be updated before this frontend can work fully.

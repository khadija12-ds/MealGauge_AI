from pathlib import Path
import requests
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------
# 1. Project paths and page configuration
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
TRAIN_PATH = DATA_DIR / "train_features.csv"
TEST_PATH = DATA_DIR / "test_features.csv"
PREDICTIONS_PATH = DATA_DIR / "test_predictions.csv"
MODEL_PATH = MODEL_DIR / "food_waste_model.pkl"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"
VALIDATION_PATH = MODEL_DIR / "best_model_validation_predictions.csv"
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="MealGauge AI | Food Intelligence",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    :root { --ink:#142b45; --muted:#64748b; --teal:#0f766e; --line:#e4eaf1; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:linear-gradient(145deg,#f4f7fb 0%,#f7fbfa 52%,#f5f6fc 100%); }
    [data-testid="stHeader"] { background:rgba(247,250,252,.82); }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#101b35 0%,#142b45 58%,#123c46 100%); border-right:1px solid rgba(255,255,255,.08); }
    [data-testid="stSidebar"] * { color:#f4f7ff !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 10px; border-radius:10px; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:rgba(255,255,255,.09); }
    [data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.16); }
    .hero { position:relative; overflow:hidden; padding:1.8rem 2rem; border:1px solid rgba(255,255,255,.18); border-radius:24px; color:white;
        background:linear-gradient(112deg,#10243d 0%,#126b70 58%,#36568e 100%);
        box-shadow:0 18px 42px rgba(16,42,67,.16); margin:0 0 1.35rem 0; }
    .hero:after { content:''; position:absolute; width:230px; height:230px; border:1px solid rgba(255,255,255,.13); border-radius:50%; right:-55px; top:-105px; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
    .hero h1 { color:#fff; font-size:2.25rem; letter-spacing:-.8px; margin:0; font-weight:800; }
    .hero p { color:#e3f5f4; margin:.42rem 0 0 0; font-size:1rem; }
    .hero-kicker { color:#b9e7e3; font-size:.72rem; font-weight:800; letter-spacing:1.7px; text-transform:uppercase; margin-bottom:.42rem; }
    .workspace-strip { display:flex; align-items:center; gap:8px; margin:-.15rem 0 1.2rem; color:#64748b; font-size:.82rem; }
    .workspace-dot { width:7px; height:7px; background:#14b8a6; border-radius:50%; display:inline-block; box-shadow:0 0 0 4px rgba(20,184,166,.12); }
    .section-note { color:var(--muted); font-size:.93rem; margin-top:-.42rem; margin-bottom:1rem; }
    div[data-testid="stMetric"] { background:rgba(255,255,255,.94); border:1px solid var(--line); padding:16px 18px; border-radius:17px; box-shadow:0 7px 22px rgba(15,23,42,.045); transition:transform .18s ease,box-shadow .18s ease; }
    div[data-testid="stMetric"]:hover { transform:translateY(-2px); box-shadow:0 11px 26px rgba(15,23,42,.075); }
    div[data-testid="stMetricLabel"] { color:#63748a; font-weight:600; }
    div[data-testid="stMetricValue"] { color:#102a43; font-weight:800; letter-spacing:-.5px; }
    div[data-testid="stMetricDelta"] { font-weight:600; }
    .info-card { background:white; border:1px solid var(--line); border-radius:17px; padding:1.05rem 1.15rem; box-shadow:0 7px 22px rgba(15,23,42,.04); }
    .small-muted { color:var(--muted); font-size:.85rem; }
    .stButton button,.stFormSubmitButton button,.stDownloadButton button { border-radius:11px; font-weight:700; min-height:2.65rem; transition:all .18s ease; }
    .stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"] { background:linear-gradient(105deg,#0f766e,#176b70); border:0; box-shadow:0 5px 14px rgba(15,118,110,.18); }
    .stButton button:hover,.stFormSubmitButton button:hover,.stDownloadButton button:hover { transform:translateY(-1px); }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:13px; overflow:hidden; }
    [data-testid="stPlotlyChart"] { background:rgba(255,255,255,.88); border:1px solid var(--line); border-radius:16px; padding:8px 8px 0; box-shadow:0 5px 18px rgba(15,23,42,.025); }
    [data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input,[data-testid="stSelectbox"] div[data-baseweb="select"] { border-radius:10px; }
    [data-testid="stExpander"] { border:1px solid var(--line); border-radius:13px; background:rgba(255,255,255,.75); }
    h1,h2,h3 { color:var(--ink); letter-spacing:-.35px; }
    h2 { font-weight:800; } h3 { font-weight:700; }
    footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# 2. Cached data and model loading
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(path_string):
    path = Path(path_string)
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

@st.cache_resource(show_spinner=False)
def load_model(path_string):
    path = Path(path_string)
    if path.exists():
        return joblib.load(path)
    return None

train_df = load_csv(str(TRAIN_PATH))
test_df = load_csv(str(TEST_PATH))
prediction_df = load_csv(str(PREDICTIONS_PATH))
model_results = load_csv(str(COMPARISON_PATH))
feature_importance = load_csv(str(IMPORTANCE_PATH))
validation_df = load_csv(str(VALIDATION_PATH))
model = load_model(str(MODEL_PATH))

# Support the saved model even when optional analysis artifacts are absent.
if not model_results.empty and "RMSE" in model_results.columns:
    model_results = model_results.sort_values("RMSE", ascending=True)

# ------------------------------------------------------------
# 3. Reusable helpers
# ------------------------------------------------------------
def format_number(value, digits=2):
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"

def api_health():
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        response.raise_for_status()
        return response.json(), None
    except requests.exceptions.RequestException as error:
        return None, str(error)

def numeric_columns(data):
    return data.select_dtypes(include=np.number).columns.tolist()

def get_model_feature_names(fitted_model, data):
    try:
        names = list(fitted_model.named_steps["preprocessor"].feature_names_in_)
        return names
    except Exception:
        return [c for c in data.columns if c not in ["ID", "date", "food_waste_kg"]]

def build_prediction_input(fitted_model, data):
    feature_names = get_model_feature_names(fitted_model, data)
    row = {}
    for col in feature_names:
        if col not in data.columns:
            continue
        series = data[col]
        if pd.api.types.is_numeric_dtype(series):
            value = float(series.median()) if series.notna().any() else 0.0
            row[col] = value
        else:
            modes = series.dropna().mode()
            row[col] = modes.iloc[0] if not modes.empty else "Unknown"
    return feature_names, row

# ------------------------------------------------------------
# 4. Sidebar navigation and system status
# ------------------------------------------------------------
st.sidebar.markdown("# 🍽️ MealGauge AI")
st.sidebar.caption("SMART FOOD-WASTE INTELLIGENCE")
st.sidebar.markdown("---")
page_labels = {
    "Executive Overview": "◈  Executive Overview",
    "Dataset Explorer": "▦  Dataset Explorer",
    "Analytics Studio": "⌁  Analytics Studio",
    "Model Intelligence": "◉  Model Intelligence",
    "Prediction Studio": "✦  Prediction Studio",
    "AI Knowledge Assistant": "✧  AI Knowledge Assistant",
    "System & Project": "⚙  System & Project",
}
page = st.sidebar.radio(
    "WORKSPACE",
    list(page_labels),
    format_func=lambda item: page_labels[item],
)
st.sidebar.markdown("---")
health_data, health_error = api_health()
if health_data:
    st.sidebar.success("FastAPI backend connected")
    st.sidebar.caption(f"Local model: {health_data.get('ollama_model', 'Ollama')}")
else:
    st.sidebar.warning("AI backend is offline")
    st.sidebar.caption("Analytics and local ML prediction can still be used.")
st.sidebar.caption("MealGauge AI • Data Science Project")

# ------------------------------------------------------------
# 5. Shared hero header
# ------------------------------------------------------------
st.markdown(
    '<div class="hero"><div class="hero-kicker">Food intelligence platform</div>'
    '<h1>MealGauge AI</h1>'
    '<p>Smart Food Waste & Demand Prediction · Turning kitchen data into better decisions</p></div>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="workspace-strip"><span class="workspace-dot"></span>'
    f'<span>MEALGAUGE WORKSPACE</span><span>›</span><b>{page}</b></div>',
    unsafe_allow_html=True,
)

if train_df.empty:
    st.error(f"Training dataset was not found: {TRAIN_PATH}")
    st.info("Run Notebooks 01–04 and confirm that data/processed/train_features.csv exists.")
    st.stop()

# ------------------------------------------------------------
# PAGE 1 — EXECUTIVE OVERVIEW
# ------------------------------------------------------------
if page == "Executive Overview":
    st.subheader("Executive Overview")
    st.markdown('<p class="section-note">A quick snapshot of the dataset, food-waste patterns, and model readiness.</p>', unsafe_allow_html=True)
    target_available = "food_waste_kg" in train_df.columns
    avg_waste = train_df["food_waste_kg"].mean() if target_available else np.nan
    total_waste = train_df["food_waste_kg"].sum() if target_available else np.nan
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Records", f"{len(train_df):,}")
    c2.metric("Available Features", f"{train_df.shape[1] - int(target_available):,}")
    c3.metric("Average Food Waste", f"{avg_waste:.2f} kg" if target_available else "N/A")
    c4.metric("Total Recorded Waste", f"{total_waste:,.1f} kg" if target_available else "N/A")

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("### Food waste distribution")
        if target_available:
            fig = px.histogram(train_df, x="food_waste_kg", nbins=30, marginal="box",
                               color_discrete_sequence=["#0f766e"],
                               labels={"food_waste_kg": "Food waste (kg)"})
            fig.update_layout(height=350, template="plotly_white", showlegend=False,
                              margin=dict(l=20, r=20, t=25, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Target column food_waste_kg is not present in the processed training data.")
    with right:
        st.markdown("### Data quality snapshot")
        quality = pd.DataFrame({"Missing Values": train_df.isna().sum()})
        quality = quality[quality["Missing Values"] > 0].sort_values("Missing Values", ascending=False)
        if quality.empty:
            st.success("No missing values detected in the processed training dataset.")
        else:
            st.dataframe(quality, use_container_width=True)
        st.metric("Duplicate Rows", f"{int(train_df.duplicated().sum()):,}")

    st.markdown("### Latest model snapshot")
    if not model_results.empty:
        best = model_results.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Best Model", str(best.get("Model", "Not available")))
        b.metric("Lowest RMSE", format_number(best.get("RMSE")))
        c.metric("R² Score", format_number(best.get("R2 Score")))
    else:
        st.warning("Model comparison file is missing. Run Notebook 05 to generate it.")
    st.markdown("### Dataset preview")
    st.dataframe(train_df.head(8), use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# PAGE 2 — DATASET EXPLORER
# ------------------------------------------------------------
elif page == "Dataset Explorer":
    st.subheader("Dataset Explorer")
    st.markdown('<p class="section-note">Inspect records, filter columns, and understand the structure of the processed data.</p>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    d1.metric("Rows", f"{len(train_df):,}")
    d2.metric("Columns", f"{train_df.shape[1]:,}")
    d3.metric("Missing Cells", f"{int(train_df.isna().sum().sum()):,}")
    selected_columns = st.multiselect("Choose columns to display", train_df.columns.tolist(), default=train_df.columns.tolist())
    filtered = train_df[selected_columns].copy() if selected_columns else train_df.iloc[:, 0:0]
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("⬇ Download filtered dataset (CSV)", filtered.to_csv(index=False).encode("utf-8"),
                       file_name="mealgauge_filtered_dataset.csv", mime="text/csv")
    st.markdown("### Column profile")
    profile = pd.DataFrame({
        "Column": train_df.columns,
        "Data Type": [str(train_df[c].dtype) for c in train_df.columns],
        "Non-null Values": [int(train_df[c].notna().sum()) for c in train_df.columns],
        "Missing Values": [int(train_df[c].isna().sum()) for c in train_df.columns],
        "Unique Values": [int(train_df[c].nunique(dropna=True)) for c in train_df.columns],
    })
    st.dataframe(profile, use_container_width=True, hide_index=True)
    if not test_df.empty:
        with st.expander("View test dataset preview"):
            st.dataframe(test_df.head(20), use_container_width=True, hide_index=True)
    if not prediction_df.empty:
        with st.expander("View generated test predictions"):
            st.dataframe(prediction_df.head(30), use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# PAGE 3 — ANALYTICS STUDIO
# ------------------------------------------------------------
elif page == "Analytics Studio":
    st.subheader("Analytics Studio")
    st.markdown('<p class="section-note">Explore relationships between kitchen operations, environment, and food waste.</p>', unsafe_allow_html=True)
    numeric = numeric_columns(train_df)
    categorical = train_df.select_dtypes(exclude=np.number).columns.tolist()
    if "food_waste_kg" in train_df.columns:
        st.markdown("### Correlation heatmap")
        corr_cols = st.multiselect("Select numeric variables for correlation", numeric,
                                   default=numeric[:min(len(numeric), 8)])
        if len(corr_cols) >= 2:
            corr = train_df[corr_cols].corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="Tealgrn",
                            zmin=-1, zmax=1, title="Feature correlation matrix")
            fig.update_layout(height=520, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Select at least two numeric columns to display the correlation heatmap.")

        st.markdown("### Relationship explorer")
        x_options = [c for c in numeric if c != "food_waste_kg"]
        if x_options:
            x_col = st.selectbox("X-axis variable", x_options, index=0)
            colour_options = ["None"] + categorical
            colour_col = st.selectbox("Colour points by", colour_options, index=0)
            plot_data = train_df[[x_col, "food_waste_kg"] + ([colour_col] if colour_col != "None" else [])].dropna()
            fig = px.scatter(plot_data, x=x_col, y="food_waste_kg",
                             color=colour_col if colour_col != "None" else None,
                             opacity=.72,
                             labels={x_col: x_col.replace("_", " "), "food_waste_kg": "Food waste (kg)"},
                             title=f"{x_col.replace('_', ' ').title()} vs Food Waste")
            fig.update_layout(height=440, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Food waste by category")
        group_candidates = [c for c in categorical if train_df[c].nunique(dropna=True) <= 30]
        if group_candidates:
            group_col = st.selectbox("Group records by", group_candidates)
            grouped = train_df.groupby(group_col, dropna=False)["food_waste_kg"].agg(["mean", "median", "count"]).reset_index()
            grouped = grouped.sort_values("mean", ascending=False)
            fig = px.bar(grouped, x=group_col, y="mean", color="mean", color_continuous_scale="Tealgrn",
                         hover_data=["median", "count"], title="Average food waste by group",
                         labels={"mean": "Average food waste (kg)"})
            fig.update_layout(height=400, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No suitable low-cardinality categorical column was found.")

        if "date" in train_df.columns:
            st.markdown("### Food waste over time")
            time_data = train_df[["date", "food_waste_kg"]].copy()
            time_data["date"] = pd.to_datetime(time_data["date"], errors="coerce")
            time_data = time_data.dropna().sort_values("date")
            if not time_data.empty:
                time_data["month"] = time_data["date"].dt.to_period("M").astype(str)
                monthly = time_data.groupby("month", as_index=False)["food_waste_kg"].mean()
                fig = px.line(monthly, x="month", y="food_waste_kg", markers=True,
                              title="Monthly average food waste", labels={"food_waste_kg": "Average food waste (kg)"})
                fig.update_layout(height=380, template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("The target column food_waste_kg is required for target-based analytics.")

# ------------------------------------------------------------
# PAGE 4 — MODEL INTELLIGENCE
# ------------------------------------------------------------
elif page == "Model Intelligence":
    st.subheader("Model Intelligence")
    st.markdown('<p class="section-note">Compare the three regression models using the evaluation results saved by Notebook 05.</p>', unsafe_allow_html=True)
    if model_results.empty:
        st.warning("Model comparison results are missing. Run Notebook 05 first.")
    else:
        st.dataframe(model_results, use_container_width=True, hide_index=True)
        metric_options = [c for c in ["MAE", "RMSE", "R2 Score"] if c in model_results.columns]
        if metric_options:
            metric = st.selectbox("Select evaluation metric", metric_options)
            fig = px.bar(model_results, x="Model", y=metric, color="Model", text_auto=".3f",
                         title=f"Model comparison — {metric}", color_discrete_sequence=px.colors.qualitative.Safe)
            fig.update_layout(height=420, template="plotly_white", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        best = model_results.sort_values("RMSE").iloc[0] if "RMSE" in model_results.columns else model_results.iloc[0]
        st.success(f"Selected model based on the lowest validation RMSE: {best.get('Model', 'Not available')}")

    if not feature_importance.empty and {"Feature", "Importance"}.issubset(feature_importance.columns):
        st.markdown("### Feature importance")
        top_n = st.slider("Number of features to display", min_value=5, max_value=max(5, min(20, len(feature_importance))), value=min(10, max(5, len(feature_importance))))
        top = feature_importance.head(top_n).sort_values("Importance", ascending=True)
        fig = px.bar(top, x="Importance", y="Feature", orientation="h", color="Importance",
                     color_continuous_scale="Tealgrn", title="Permutation feature importance")
        fig.update_layout(height=max(350, top_n * 32), template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Permutation importance describes how model performance changes when a feature is shuffled; it does not prove causation.")
    else:
        st.info("Feature importance is optional. Run Notebook 06 to generate models/feature_importance.csv.")

    if not validation_df.empty:
        with st.expander("Validation prediction analysis"):
            st.dataframe(validation_df.head(50), use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# PAGE 5 — PREDICTION STUDIO
# ------------------------------------------------------------
elif page == "Prediction Studio":
    st.subheader("Food Waste Prediction Studio")
    st.markdown('<p class="section-note">Enter kitchen and environmental conditions to estimate food waste with the trained model.</p>', unsafe_allow_html=True)
    if model is None:
        st.error("Saved model not found. Run Notebook 05 and confirm models/food_waste_model.pkl exists.")
    else:
        feature_names, default_row = build_prediction_input(model, train_df)
        if not feature_names:
            st.error("Could not identify the trained model input features.")
        else:
            st.info("The form uses the same input columns expected by the saved preprocessing + regression pipeline.")
            with st.form("prediction_form"):
                inputs = {}
                columns = st.columns(2)
                for index, feature in enumerate(feature_names):
                    if feature not in train_df.columns:
                        continue
                    series = train_df[feature]
                    container = columns[index % 2]
                    with container:
                        if pd.api.types.is_numeric_dtype(series):
                            default = float(default_row.get(feature, 0.0))
                            low = float(series.min()) if series.notna().any() else default - 100
                            high = float(series.max()) if series.notna().any() else default + 100
                            if not np.isfinite(low): low = default - 100
                            if not np.isfinite(high): high = default + 100
                            if low == high:
                                low, high = default - 100, default + 100
                            step = 1.0 if pd.api.types.is_integer_dtype(series) else 0.1
                            inputs[feature] = st.number_input(feature.replace("_", " ").title(),
                                                              min_value=float(low), max_value=float(high),
                                                              value=float(np.clip(default, low, high)), step=step)
                        else:
                            choices = sorted(series.dropna().astype(str).unique().tolist())
                            if not choices:
                                choices = [str(default_row.get(feature, "Unknown"))]
                            default_value = str(default_row.get(feature, choices[0]))
                            default_index = choices.index(default_value) if default_value in choices else 0
                            inputs[feature] = st.selectbox(feature.replace("_", " ").title(), choices, index=default_index)
                submitted = st.form_submit_button("⚡ Predict Food Waste", use_container_width=True)
            if submitted:
                input_frame = pd.DataFrame([inputs], columns=feature_names)
                try:
                    prediction = float(model.predict(input_frame)[0])
                    prediction = max(0.0, prediction)
                    st.markdown("### Prediction result")
                    p1, p2 = st.columns([1, 2])
                    p1.metric("Estimated Food Waste", f"{prediction:.2f} kg")
                    with p2:
                        st.markdown("<div class='info-card'><b>Interpretation</b><br>Estimated food waste for the entered operating conditions. This is a model estimate, not a measured value.</div>", unsafe_allow_html=True)
                    st.dataframe(input_frame, use_container_width=True, hide_index=True)
                except Exception as error:
                    st.error(f"Prediction failed: {error}")

# ------------------------------------------------------------
# PAGE 6 — AI KNOWLEDGE ASSISTANT
# ------------------------------------------------------------
elif page == "AI Knowledge Assistant":
    st.subheader("MealGauge AI Knowledge Assistant")
    st.markdown('<p class="section-note">Ask questions about the MealGauge project and its dataset using TF-IDF retrieval + local Ollama.</p>', unsafe_allow_html=True)
    if health_data:
        st.success(f"Backend online • {health_data.get('ollama_model', 'Local Ollama model')}")
    else:
        st.warning("FastAPI is not connected. Start the backend in a separate terminal to use the AI assistant.")
    question = st.text_area("Ask a question", placeholder="Example: Which factors are included in the MealGauge dataset?", value=st.session_state.get("suggested_question", ""), height=110, max_chars=500)
    if st.button("Ask MealGauge AI", type="primary", disabled=not bool(question.strip())):
        try:
            with st.spinner("Retrieving project context and generating an answer..."):
                response = requests.post(f"{API_URL}/ask", json={"question": question.strip()}, timeout=180)
                response.raise_for_status()
                answer = response.json().get("answer", "No answer was returned.")
            st.markdown("### AI response")
            st.markdown(answer)
        except requests.exceptions.RequestException as error:
            st.error(f"Could not reach the AI backend: {error}")
    st.markdown("### Suggested questions")
    examples = [
        "Which factors are included in the MealGauge dataset?",
        "What is the target variable in this project?",
        "Which machine-learning models were compared?",
        "What does the food waste prediction represent?",
    ]
    for item in examples:
        if st.button(item, key=f"suggest_{item}"):
            st.session_state["suggested_question"] = item
            st.rerun()
    if st.session_state.get("suggested_question"):
        st.caption("Suggested question selected: " + st.session_state["suggested_question"])
        st.text("Copy it into the question box above to ask the assistant.")

# ------------------------------------------------------------
# PAGE 7 — SYSTEM & PROJECT
# ------------------------------------------------------------
elif page == "System & Project":
    st.subheader("System Health & Project Information")
    st.markdown("### Integration status")
    status_rows = [
        {"Component": "Processed training dataset", "Status": "Available" if TRAIN_PATH.exists() else "Missing", "Path": str(TRAIN_PATH)},
        {"Component": "Processed test dataset", "Status": "Available" if TEST_PATH.exists() else "Missing", "Path": str(TEST_PATH)},
        {"Component": "Trained ML pipeline", "Status": "Available" if MODEL_PATH.exists() else "Missing", "Path": str(MODEL_PATH)},
        {"Component": "Model comparison", "Status": "Available" if COMPARISON_PATH.exists() else "Missing", "Path": str(COMPARISON_PATH)},
        {"Component": "Feature importance", "Status": "Available" if IMPORTANCE_PATH.exists() else "Optional / Missing", "Path": str(IMPORTANCE_PATH)},
        {"Component": "FastAPI + Ollama", "Status": "Connected" if health_data else "Offline", "Path": API_URL},
    ]
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)
    st.markdown("### Project pipeline")
    st.markdown("""
    1. **Data inspection and cleaning** — understand and prepare the source dataset.
    2. **Exploratory analysis** — identify distributions and relationships.
    3. **Feature engineering** — prepare model-ready features.
    4. **Model training and analysis** — compare Decision Tree, KNN, and Linear Regression.
    5. **RAG knowledge assistant** — retrieve project context with TF-IDF and generate answers with local Ollama.
    6. **FastAPI backend** — expose the AI assistant through API endpoints.
    7. **Streamlit dashboard** — bring analytics, predictions, and AI assistance into one interface.
    """)
    st.caption("Model estimates and observed dataset values should be interpreted separately. Correlation and feature importance do not establish causation.")

st.markdown("---")
st.caption("MealGauge AI • Smart Food Waste & Demand Prediction System • Built with Python, Scikit-learn, FastAPI, Ollama and Streamlit")

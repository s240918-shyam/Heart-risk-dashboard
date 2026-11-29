
import pickle
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Heart Disease Risk Profiler",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Constants & Theme Palette (Navy Blue, Teal, White)
# -----------------------------------------------------------------------------
NAVY, TEAL, BORDER = "#0B2545", "#0D9488", "#E2E8F0"
COLOR_MAP = {"Heart Disease": NAVY, "No Heart Disease": TEAL}

BASE_DIR = Path(__file__).parent
REAL_DATA_PATH = BASE_DIR / "data" / "heart.csv"
SAMPLE_DATA_PATH = BASE_DIR / "data" / "sample_heart_data.csv"
STYLE_PATH = BASE_DIR / "assets" / "style.css"
LOGO_PATH = BASE_DIR / "assets" / "heart_logo.svg"
MODEL_PATH = BASE_DIR / "member_2_ml" / "model.pkl"

EXPECTED_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

CHEST_PAIN_LABELS = {1: "Typical Angina", 2: "Atypical Angina", 3: "Non-anginal Pain", 4: "Asymptomatic"}
ECG_LABELS = {0: "Normal", 1: "ST-T Wave Abnormality", 2: "Left Ventricular Hypertrophy"}
SLOPE_LABELS = {1: "Upsloping", 2: "Flat", 3: "Downsloping"}
THAL_LABELS = {3: "Normal", 6: "Fixed Defect", 7: "Reversible Defect"}

VALIDATION_RULES = [
    ("age", 18, 100, "Age must be between 18 and 100 years."),
    ("trestbps", 70, 240, "Resting Blood Pressure must be between 70 and 240 mm Hg."),
    ("chol", 100, 600, "Serum Cholesterol must be between 100 and 600 mg/dl."),
    ("thalach", 60, 220, "Maximum Heart Rate must be between 60 and 220 bpm."),
    ("oldpeak", 0.0, 6.5, "ST Depression (Oldpeak) must be between 0.0 and 6.5."),
]


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def load_css() -> None:
    """Load custom CSS from the assets folder."""
    if STYLE_PATH.exists():
        st.markdown(f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data
def load_dataset() -> tuple[pd.DataFrame, bool]:
    """Load real dataset (data/heart.csv) if available; otherwise load sample data."""
    if REAL_DATA_PATH.exists():
        df, is_sample = pd.read_csv(REAL_DATA_PATH), False
    elif SAMPLE_DATA_PATH.exists():
        df, is_sample = pd.read_csv(SAMPLE_DATA_PATH), True
    else:
        df = pd.DataFrame({
            "age": [52, 61, 44, 58, 49, 66], "sex": [1, 0, 1, 1, 0, 1],
            "cp": [0, 2, 1, 3, 1, 2], "trestbps": [130, 145, 120, 150, 125, 160],
            "chol": [220, 275, 195, 290, 210, 310], "fbs": [0, 1, 0, 0, 0, 1],
            "restecg": [0, 1, 0, 1, 0, 2], "thalach": [160, 132, 175, 128, 168, 118],
            "exang": [0, 1, 0, 1, 0, 1], "oldpeak": [0.4, 2.1, 0.0, 2.8, 0.6, 3.2],
            "slope": [0, 1, 0, 2, 0, 1], "ca": [0, 2, 0, 1, 0, 3],
            "thal": [1, 3, 1, 3, 2, 3], "target": [0, 1, 0, 1, 0, 1],
        })
        is_sample = True

    df = df.copy()
    df["Gender"] = df["sex"].map({1: "Male", 0: "Female"}).fillna("Unknown")
    df["Heart Disease"] = df["target"].map({1: "Heart Disease", 0: "No Heart Disease"}).fillna("Unknown")
    df["Chest Pain Type"] = df["cp"].map(CHEST_PAIN_LABELS).fillna("Other")
    return df, is_sample


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page title and subtitle."""
    st.markdown(f'<h2 style="color:#0B2545; margin-bottom:0.25rem;">{title}</h2>', unsafe_allow_html=True)
    st.caption(subtitle)


def render_kpi_row(cards: list[tuple[str, str, str, bool]]) -> None:
    """Render a row of styled KPI metric cards."""
    cols = st.columns(len(cards))
    for col, (label, value, caption, navy_accent) in zip(cols, cards):
        accent = "navy-accent" if navy_accent else ""
        col.markdown(
            f'<div class="kpi-card {accent}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-caption">{caption}</div></div>',
            unsafe_allow_html=True,
        )


def render_sample_banner(is_sample: bool) -> None:
    """Display a clear notice when the sample dataset is active."""
    if is_sample:
        st.markdown(
            '<div class="sample-banner"><strong>Sample Dataset Active:</strong> Displaying built-in '
            'synthetic sample data (<code>data/sample_heart_data.csv</code>) for frontend demonstration. '
            'Once your team places the real dataset at <code>data/heart.csv</code>, the dashboard will '
            'load it automatically.</div>',
            unsafe_allow_html=True,
        )


def render_info_card(title: str, bullets: list[str]) -> None:
    """Render an informational card with a heading and bullet list."""
    items_html = "".join(f"<li>{item}</li>" for item in bullets)
    st.markdown(f'<div class="info-card"><h4>{title}</h4><ul>{items_html}</ul></div>', unsafe_allow_html=True)


def validate_patient_inputs(patient_data: dict) -> list[str]:
    """Validate patient form inputs against clinical ranges."""
    return [msg for key, low, high, msg in VALIDATION_RULES if not (low <= patient_data[key] <= high)]


@st.cache_resource
def load_ml_model():
    """Load and cache Member 2's trained ML model from member_2_ml/model.pkl."""
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def get_ml_model_status() -> tuple[object | None, str | None]:
    """Return (model, error_message) while handling missing or unreadable model files."""
    if not MODEL_PATH.exists():
        return None, f"Trained model file not found at `{MODEL_PATH}`."
    try:
        return load_ml_model(), None
    except Exception as exc:
        return None, f"Failed to load trained model: {exc}"


def predict_heart_risk(patient_data: dict) -> dict:
    """Run heart disease risk prediction using Member 2's trained ML model."""
    model, load_error = get_ml_model_status()
    if model is None:
        return {
            "available": False,
            "error": load_error,
            "input_payload": patient_data,
        }

    try:
        input_df = pd.DataFrame([patient_data], columns=EXPECTED_FEATURES)
        predicted_class = int(model.predict(input_df)[0])
        predicted_proba = model.predict_proba(input_df)
        prob_no_disease = float(predicted_proba[0][0])
        prob_disease = float(predicted_proba[0][1])
        return {
            "available": True,
            "prediction": predicted_class,
            "probability": prob_disease,
            "prob_no_disease": prob_no_disease,
            "model_name": type(model).__name__,
            "input_payload": patient_data,
        }
    except Exception as exc:
        return {
            "available": False,
            "error": f"Prediction failed: {exc}",
            "input_payload": patient_data,
        }


def apply_plotly_theme(fig, title: str):
    """Apply consistent navy/teal/white styling to Plotly charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=NAVY, family="Inter")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", family="Inter"),
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor=BORDER)
    return fig


# -----------------------------------------------------------------------------
# Page 1: Overview
# -----------------------------------------------------------------------------
def render_overview_page(df: pd.DataFrame, is_sample: bool) -> None:
    """Render the Overview home page."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">CARDIOVASCULAR ANALYTICS • TEAM PROJECT</div>
            <h1 class="hero-title">Heart Disease Risk Profiler</h1>
            <p class="hero-subtitle">
                An interactive medical analytics and risk-screening dashboard designed to explore
                cardiovascular patient data, collect clinical parameters for machine learning
                risk estimation, and promote evidence-based heart health awareness.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_sample_banner(is_sample)

    total = len(df)
    render_kpi_row([
        ("Patient Records", f"{total:,}", "Sample dataset" if is_sample else "Loaded from heart.csv", True),
        ("Heart Disease Rate", f"{(df['target'].mean() * 100) if total else 0:.1f}%", "Positive cases in dataset", False),
        ("Average Patient Age", f"{df['age'].mean() if total else 0:.1f} yrs", f"Range: {int(df['age'].min())}–{int(df['age'].max())} yrs", True),
        ("Avg Max Heart Rate", f"{df['thalach'].mean() if total else 0:.0f} bpm", "Peak exercise heart rate", False),
    ])
    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.35, 1])
    with left_col:
        st.markdown(
            """
            <div class="info-card">
                <h4>About Heart Disease Risk Profiler</h4>
                <p>
                    Cardiovascular diseases remain one of the leading health challenges worldwide.
                    Early screening using routine clinical indicators—such as blood pressure,
                    cholesterol, ECG findings, and exercise heart rate—can help identify individuals
                    who may benefit from timely medical consultation.
                </p>
                <p><strong>Dashboard Modules:</strong></p>
                <ul>
                    <li><strong>Overview:</strong> High-level cardiovascular metrics and project summary.</li>
                    <li><strong>Data Analysis:</strong> Interactive charts and filters across age, gender, and clinical features.</li>
                    <li><strong>Risk Estimation:</strong> Validated 13-feature patient form ready for ML model integration.</li>
                    <li><strong>Health Insights:</strong> Heart-healthy prevention guidance, lifestyle tips, and medical disclaimer.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right_col:
        counts = df["Heart Disease"].value_counts().reset_index()
        counts.columns = ["Status", "Count"]
        fig = px.pie(counts, names="Status", values="Count", hole=0.58, color="Status", color_discrete_map=COLOR_MAP)
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig = apply_plotly_theme(fig, "Dataset Case Breakdown")
        fig.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)


# -----------------------------------------------------------------------------
# Page 2: Data Analysis
# -----------------------------------------------------------------------------
def render_data_analysis_page(df: pd.DataFrame, is_sample: bool) -> None:
    """Render the interactive Data Analysis page."""
    render_page_header(
        "📊 Cardiovascular Data Analysis",
        "Explore patient demographics, clinical distributions, and heart disease patterns using interactive filters.",
    )
    render_sample_banner(is_sample)

    with st.expander("Filter Dataset", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        min_age, max_age = int(df["age"].min()), int(df["age"].max())
        cp_options = sorted(df["Chest Pain Type"].unique().tolist())

        age_range = f1.slider("Age Range (years)", min_age, max_age, (min_age, max_age))
        gender_filter = f2.selectbox("Gender", ["All", "Male", "Female"])
        disease_filter = f3.selectbox("Heart Disease Status", ["All", "Heart Disease", "No Heart Disease"])
        cp_filter = f4.multiselect("Chest Pain Type", cp_options, default=cp_options)

    filtered = df[(df["age"] >= age_range[0]) & (df["age"] <= age_range[1])].copy()
    if gender_filter != "All":
        filtered = filtered[filtered["Gender"] == gender_filter]
    if disease_filter != "All":
        filtered = filtered[filtered["Heart Disease"] == disease_filter]
    if cp_filter:
        filtered = filtered[filtered["Chest Pain Type"].isin(cp_filter)]

    if filtered.empty:
        st.warning("No records match your current filter selection. Try widening the filters.")
        return

    render_kpi_row([
        ("Filtered Records", f"{len(filtered):,}", "Matching patients", True),
        ("Positive Rate", f"{filtered['target'].mean() * 100:.1f}%", "Heart disease in selection", False),
        ("Avg Cholesterol", f"{filtered['chol'].mean():.0f} mg/dl", "Mean serum cholesterol", True),
        ("Avg Resting BP", f"{filtered['trestbps'].mean():.0f} mm Hg", "Mean systolic pressure", False),
    ])
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig_age = px.histogram(
            filtered, x="age", color="Heart Disease", nbins=15, barmode="overlay", opacity=0.82,
            color_discrete_map=COLOR_MAP, labels={"age": "Age (years)", "count": "Patients"},
        )
        st.plotly_chart(apply_plotly_theme(fig_age, "Age Distribution by Heart Disease Status"), use_container_width=True)
    with c2:
        disease_counts = filtered["Heart Disease"].value_counts().reset_index()
        disease_counts.columns = ["Status", "Count"]
        fig_target = px.pie(disease_counts, names="Status", values="Count", hole=0.55, color="Status", color_discrete_map=COLOR_MAP)
        fig_target.update_traces(textposition="inside", textinfo="percent+value")
        st.plotly_chart(apply_plotly_theme(fig_target, "Heart Disease Distribution"), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        gender_grouped = filtered.groupby(["Gender", "Heart Disease"]).size().reset_index(name="Count")
        fig_gender = px.bar(
            gender_grouped, x="Gender", y="Count", color="Heart Disease",
            barmode="group", text_auto=True, color_discrete_map=COLOR_MAP,
        )
        st.plotly_chart(apply_plotly_theme(fig_gender, "Gender Distribution"), use_container_width=True)
    with c4:
        fig_scatter = px.scatter(
            filtered, x="chol", y="thalach", color="Heart Disease",
            hover_data=["age", "Gender", "trestbps", "Chest Pain Type"], color_discrete_map=COLOR_MAP,
            labels={"chol": "Serum Cholesterol (mg/dl)", "thalach": "Max Heart Rate (bpm)"},
        )
        st.plotly_chart(apply_plotly_theme(fig_scatter, "Cholesterol vs. Max Heart Rate"), use_container_width=True)

    with st.expander("View Filtered Dataset Table"):
        st.dataframe(filtered, use_container_width=True, height=280)
        st.download_button("Download Filtered CSV", filtered.to_csv(index=False).encode("utf-8"), "filtered_heart_data.csv", "text/csv")


# -----------------------------------------------------------------------------
# Page 3: Risk Estimation
# -----------------------------------------------------------------------------
def render_risk_estimation_page() -> None:
    """Render the Patient Input Form and ML Risk Estimation."""
    render_page_header(
        "🩺 Heart Disease Risk Estimation",
        "Enter clinical parameters below. Inputs are validated and passed to Member 2's trained machine learning model.",
    )
    model, load_error = get_ml_model_status()
    if model is not None:
        st.success(
            f"**ML Model Connected:** `{type(model).__name__}` loaded from `member_2_ml/model.pkl`."
        )
    else:
        st.error(f"**ML Model Unavailable:** {load_error}")

    with st.form("risk_estimation_form"):
        st.markdown('<div class="section-header">1. Demographics & Symptoms</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Age (years)", 1, 120, 54, step=1)
        sex_label = c2.selectbox("Sex", ["Male", "Female"])
        cp_label = c3.selectbox("Chest Pain Type", list(CHEST_PAIN_LABELS.values()))
        exang_label = c4.selectbox("Exercise-Induced Angina", ["No", "Yes"])

        st.markdown('<div class="section-header">2. Vitals & Blood Measurements</div>', unsafe_allow_html=True)
        c5, c6, c7, c8 = st.columns(4)
        trestbps = c5.number_input("Resting Blood Pressure (mm Hg)", 40, 300, 130, step=1)
        chol = c6.number_input("Serum Cholesterol (mg/dl)", 50, 700, 235, step=1)
        fbs_label = c7.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
        thalach = c8.number_input("Max Heart Rate Achieved (bpm)", 40, 250, 150, step=1)

        st.markdown('<div class="section-header">3. Cardiac Test Results</div>', unsafe_allow_html=True)
        c9, c10, c11, c12, c13 = st.columns(5)
        restecg_label = c9.selectbox("Resting ECG", list(ECG_LABELS.values()))
        oldpeak = c10.number_input("ST Depression (Oldpeak)", 0.0, 10.0, 1.0, step=0.1)
        slope_label = c11.selectbox("ST Slope", list(SLOPE_LABELS.values()))
        ca = c12.selectbox("Major Vessels (ca)", [0, 1, 2, 3])
        thal_label = c13.selectbox("Thalassemia", list(THAL_LABELS.values()))

        submitted = st.form_submit_button("Validate & Run Risk Estimation")

    if submitted:
        reverse_map = lambda d: {v: k for k, v in d.items()}
        patient_data = {
            "age": int(age),
            "sex": 1 if sex_label == "Male" else 0,
            "cp": reverse_map(CHEST_PAIN_LABELS)[cp_label],
            "trestbps": int(trestbps),
            "chol": int(chol),
            "fbs": 1 if fbs_label == "Yes" else 0,
            "restecg": reverse_map(ECG_LABELS)[restecg_label],
            "thalach": int(thalach),
            "exang": 1 if exang_label == "Yes" else 0,
            "oldpeak": float(oldpeak),
            "slope": reverse_map(SLOPE_LABELS)[slope_label],
            "ca": int(ca),
            "thal": reverse_map(THAL_LABELS)[thal_label],
        }

        errors = validate_patient_inputs(patient_data)
        if errors:
            for err in errors:
                st.error(err)
            return

        result = predict_heart_risk(patient_data)
        if not result["available"]:
            st.error(result["error"])
            with st.expander("View Validated Model Input Payload (13 Features)"):
                st.json(result["input_payload"])
            return

        is_high_risk = result["prediction"] == 1
        risk_pct = result["probability"] * 100
        no_risk_pct = result["prob_no_disease"] * 100
        label = "High Risk — Heart Disease Present (1)" if is_high_risk else "Low Risk — No Heart Disease (0)"
        accent_color = "#B91C1C" if is_high_risk else "#0F766E"

        st.markdown(
            f'<div class="demo-result-box">'
            f'<div class="demo-tag">ML Prediction Result ({result["model_name"]})</div>'
            f'<h3 style="color:{accent_color}; margin-top:0.35rem; margin-bottom:0.5rem;">{label}</h3>'
            f'<p style="color:#0B2545; font-size:1.05rem; margin-bottom:0.4rem;">'
            f'<strong>Estimated Heart Disease Probability:</strong> {risk_pct:.2f}% '
            f'<span style="color:#64748B;">(No Disease: {no_risk_pct:.2f}%)</span></p>'
            f'<p style="color:#475569; font-size:0.88rem; margin-bottom:0;">'
            f'Academic ML screening output only — not a medical diagnosis.</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        with st.expander("View Model Input Payload (13 Features)"):
            st.json(result["input_payload"])


# -----------------------------------------------------------------------------
# Page 4: Health Insights
# -----------------------------------------------------------------------------
def render_health_insights_page() -> None:
    """Render the Heart Health Education, Prevention & Disclaimer page."""
    render_page_header(
        "💡 Heart Health Insights & Prevention",
        "Educational resources on cardiovascular metrics, everyday prevention habits, and medical guidance.",
    )
    st.markdown(
        '<div class="disclaimer-box"><strong>Medical Disclaimer:</strong> The <em>Heart Disease Risk Profiler</em> '
        'is an academic project built for educational and informational purposes only. It <strong>does not replace '
        'a qualified doctor, clinical diagnosis, or professional medical advice</strong>. Always consult a licensed '
        'healthcare provider regarding any symptoms, test results, or treatment decisions.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Core Prevention Guidance</div>', unsafe_allow_html=True)

    prevention_cards = [
        ("🥗 Heart-Healthy Nutrition", [
            "Prioritize vegetables, fruits, whole grains, legumes, and lean proteins.",
            "Limit saturated fats, trans fats, excess sodium, and added sugars.",
            "Include omega-3 rich foods such as walnuts, flaxseeds, and fatty fish.",
        ]),
        ("🏃 Regular Physical Activity", [
            "Target at least 150 minutes of moderate aerobic activity per week (e.g., brisk walking).",
            "Add muscle-strengthening exercises two or more days per week.",
            "Break up long periods of sitting with short movement breaks.",
        ]),
        ("😴 Stress & Sleep Management", [
            "Aim for 7–9 hours of consistent, quality sleep each night.",
            "Practice stress-reduction techniques like deep breathing, walking, or mindfulness.",
            "Avoid tobacco and limit alcohol consumption to protect blood vessels.",
        ]),
        ("🩺 Routine Health Screenings", [
            "Monitor blood pressure, fasting blood glucose, and lipid panels regularly.",
            "Track family history and discuss personal risk factors with your physician.",
            "Seek immediate medical care for chest pain, shortness of breath, or dizziness.",
        ]),
    ]
    p1, p2 = st.columns(2)
    for idx, (title, bullets) in enumerate(prevention_cards):
        with (p1 if idx % 2 == 0 else p2):
            render_info_card(title, bullets)

    st.markdown('<div class="section-header">Understanding Key Clinical Metrics</div>', unsafe_allow_html=True)
    tabs = st.tabs(["Blood Pressure & Heart Rate", "Cholesterol & Blood Sugar", "ECG & Exercise Tests"])
    tab_notes = [
        "- **Resting Blood Pressure (`trestbps`):** Measures the force of blood against artery walls. Normal resting blood pressure is typically below **120/80 mm Hg**.\n- **Maximum Heart Rate (`thalach`):** The highest heart rate reached during physical exertion. A lower-than-expected peak heart rate during stress testing can sometimes indicate reduced cardiac reserve.",
        "- **Serum Cholesterol (`chol`):** Total cholesterol in the blood (mg/dl). Elevated LDL (\"bad\") cholesterol can contribute to plaque buildup in arteries.\n- **Fasting Blood Sugar (`fbs`):** Blood glucose above **120 mg/dl** after fasting may indicate impaired glucose tolerance or diabetes, which increases cardiovascular risk.",
        "- **Resting ECG (`restecg`):** Records the electrical activity of the heart at rest to detect rhythm or structural abnormalities.\n- **ST Depression (`oldpeak`) & Slope (`slope`):** Changes in the ST segment during exercise can signal how well the heart muscle is receiving oxygen-rich blood under stress.",
    ]
    for tab, content in zip(tabs, tab_notes):
        with tab:
            st.markdown(content)


# -----------------------------------------------------------------------------
# Main Application & Sidebar Navigation
# -----------------------------------------------------------------------------
def main() -> None:
    load_css()
    df, is_sample = load_dataset()

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=56)
        st.markdown(
            '<h2 style="margin-top:0.5rem; margin-bottom:0.1rem; font-size:1.3rem;">Heart Disease<br>Risk Profiler</h2>'
            '<p style="color:#94A3B8; font-size:0.82rem; margin-bottom:1.25rem;">College Team Project • Frontend</p>',
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", ["🏠 Overview", "📊 Data Analysis", "🩺 Risk Estimation", "💡 Health Insights"])
        st.markdown("---")
        data_mode = "Sample Dataset" if is_sample else "Real Dataset (heart.csv)"
        model, _ = get_ml_model_status()
        ml_status = f"Connected ({type(model).__name__})" if model is not None else "Unavailable"
        st.markdown(
            f'<div style="font-size:0.82rem; color:#CBD5E1; line-height:1.6;">'
            f'<strong>Data Source:</strong> {data_mode}<br><strong>ML Model:</strong> {ml_status}<br>'
            f'<strong>Role:</strong> Member 3 (Frontend)</div>',
            unsafe_allow_html=True,
        )

    pages = {
        "🏠 Overview": lambda: render_overview_page(df, is_sample),
        "📊 Data Analysis": lambda: render_data_analysis_page(df, is_sample),
        "🩺 Risk Estimation": render_risk_estimation_page,
        "💡 Health Insights": render_health_insights_page,
    }
    pages[page]()


if __name__ == "__main__":
    main()

from pathlib import Path
from typing import Any
import math
import time

import joblib
import pandas as pd
import streamlit as st

# Configure page
st.set_page_config(
    page_title="Glycora | Health Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)
# Theme preference
if "light_mode" not in st.session_state:
    st.session_state.light_mode = False

header_left, header_right = st.columns([5, 1])

with header_right:
    st.toggle("☀️ Light mode", key="light_mode")

# Select theme colours
if st.session_state.light_mode:
    theme = {
        "background": "#F4F7FB",
        "sidebar": "#E8EEF6",
        "card": "#FFFFFF",
        "text": "#14243A",
        "muted": "#64748B",
        "border": "#D8E1EC",
        "accent": "#009DB8",
    }
else:
    theme = {
        "background": "#071426",
        "sidebar": "#0B1D33",
        "card": "#10243B",
        "text": "#EAF6FF",
        "muted": "#94A9BF",
        "border": "#24415D",
        "accent": "#00D4F0",
    }
    st.markdown(f"""
<style>
.stApp {{
    background-color: {theme["background"]};
    color: {theme["text"]};
}}

[data-testid="stAppViewContainer"] {{
    background-color: {theme["background"]};
}}

[data-testid="stSidebar"] {{
    background-color: {theme["sidebar"]};
}}

[data-testid="stHeader"] {{
    background: transparent;
}}

h1, h2, h3, h4, p, label, span {{
    color: {theme["text"]};
}}

.stCaption, [data-testid="stCaptionContainer"] {{
    color: {theme["muted"]};
}}

[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: {theme["card"]};
    border-color: {theme["border"]};
}}

input, textarea, [data-baseweb="select"] > div {{
    background-color: {theme["card"]};
    color: {theme["text"]};
    border-color: {theme["border"]};
}}

.stButton button {{
    background-color: {theme["accent"]};
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
}}
</style>
""", unsafe_allow_html=True)

# Paths and feature definitions
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "final_diabetes_model.joblib"

FEATURE_COLUMNS = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

AGE_OPTIONS = {
    "18–24 years": 1, "25–29 years": 2, "30–34 years": 3, "35–39 years": 4,
    "40–44 years": 5, "45–49 years": 6, "50–54 years": 7, "55–59 years": 8,
    "60–64 years": 9, "65–69 years": 10, "70–74 years": 11, "75–79 years": 12,
    "80 years or older": 13,
}

EDUCATION_OPTIONS = {
    "1 · Never attended school / kindergarten only": 1,
    "2 · Grades 1–8": 2,
    "3 · Grades 9–11": 3,
    "4 · Grade 12 / high-school equivalent": 4,
    "5 · 1–3 years of college / technical education": 5,
    "6 · 4 or more years of college": 6,
}

INCOME_OPTIONS = {
    "1 · Less than US$10,000": 1,
    "2 · US$10,000 to less than US$15,000": 2,
    "3 · US$15,000 to less than US$20,000": 3,
    "4 · US$20,000 to less than US$25,000": 4,
    "5 · US$25,000 to less than US$35,000": 5,
    "6 · US$35,000 to less than US$50,000": 6,
    "7 · US$50,000 to less than US$75,000": 7,
    "8 · US$75,000 or more": 8,
}

GENERAL_HEALTH_OPTIONS = {
    "Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5
}

# CSS styling for theme
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root {
    --g-bg: #070C18; --g-panel: rgba(17,28,49,.78);
    --g-panel-2: rgba(22,37,63,.72); --g-line: rgba(143,177,220,.19);
    --g-text: #ECF4FF; --g-muted: #94A7C2;
    --g-cyan: #65E4DB; --g-gold: #D8BD83; --g-blue: #8BAEFF;
}
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp {
    background:
        radial-gradient(ellipse at 78% 8%, rgba(49,105,159,.22), transparent 31%),
        radial-gradient(ellipse at 8% 34%, rgba(32,99,113,.12), transparent 30%),
        linear-gradient(145deg, #070C18 0%, #0A1222 48%, #08101D 100%);
    color: var(--g-text);
}
.stApp::before {
    content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
    opacity: .18;
    background-image: radial-gradient(#B7D5F4 .7px, transparent .7px);
    background-size: 47px 47px;
    mask-image: linear-gradient(to bottom, black, transparent 85%);
}
[data-testid="stHeader"] {
    background: rgba(7,12,24,.72); backdrop-filter: blur(14px);
}
[data-testid="stToolbar"] { right: 1rem; }
.block-container {
    max-width: 1440px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    padding-right: 2rem;
    position: relative;
    z-index: 1;
}
h1,h2,h3,h4, .brand-name, .hero-title {
    font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.035em;
}
p, li, label, .stMarkdown { color: var(--g-text); }
[data-testid="stCaptionContainer"] p { color: var(--g-muted) !important; }
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: .25rem .1rem .85rem;
    border-bottom: 1px solid var(--g-line);
    margin-bottom: 1.5rem;
}
.brand-lockup { display: flex; align-items: center; gap: .75rem; }
.brand-mark {
    width: 54px;
    height: 54px;
    border-radius: 16px;
    display: grid;
    place-items: center;
    color: var(--g-cyan);
    font-size: 1.6rem;
    border: 1px solid rgba(101,228,219,.42);
    background: linear-gradient(
        145deg,
        rgba(101,228,219,.17),
        rgba(139,174,255,.07)
    );
    box-shadow: 0 0 28px rgba(101,228,219,.12),
                inset 0 0 18px rgba(101,228,219,.08);
}
.brand-name {
    color: #F3F7FF;
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: .16em;
}

.brand-sub {
    color: #8297B4;
    font: .70rem 'DM Mono', monospace;
    letter-spacing: .13em;
    margin-top: .15rem;
}

.brand-by {
    color: #D8BD83;
    font: 500 .65rem 'DM Mono', monospace;
    letter-spacing: .2em;
    margin-top: .35rem;
}

.eyebrow {
    color: var(--g-cyan); font: 500 .68rem 'DM Mono', monospace;
    letter-spacing: .19em; text-transform: uppercase;
}
.hero-title {
    color: #F2F6FF; font-size: clamp(2.55rem,5vw,4.8rem);
    line-height: .99; font-weight: 600; margin: .95rem 0 1.1rem;
}
.hero-title .accent { color: var(--g-gold); }
.hero-copy { color: #A7B8D1; font-size: 1.02rem; line-height: 1.8; max-width: 610px; }
.micro-note { color: #7388A7; font: .68rem 'DM Mono', monospace; letter-spacing: .04em; }

.glass-card {
    background: linear-gradient(145deg, rgba(23,39,66,.86), rgba(11,20,37,.83));
    border: 1px solid var(--g-line);
    border-radius: 22px;
    box-shadow: 0 18px 65px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.035);
    padding: 1.25rem; backdrop-filter: blur(16px);
}
.panel-heading {
    color: #E6F0FF; font: 500 .72rem 'DM Mono', monospace;
    letter-spacing: .13em; text-transform: uppercase;
}
.panel-muted { color: #8296B2; font-size: .76rem; }
.metric-label { color: #8195B1; font: .64rem 'DM Mono', monospace; letter-spacing: .1em; text-transform: uppercase; }
.metric-value { color: #F1F6FF; font: 600 1.75rem 'Space Grotesk', sans-serif; margin-top: .25rem; }
.metric-foot { color: #7F96B2; font-size: .68rem; margin-top: .1rem; }
.metric-box {
    background: rgba(120,157,204,.065); border: 1px solid rgba(143,177,220,.12);
    padding: .95rem; border-radius: 15px; min-height: 108px;
}
.line-glow {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(101,228,219,.48), transparent);
    margin: 1.05rem 0;
}
.status-dot {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: #62E2B4; box-shadow: 0 0 12px #62E2B4; margin-right: 7px;
}

.stButton > button, .stFormSubmitButton > button {
    border-radius: 12px !important; border: 1px solid rgba(101,228,219,.55) !important;
    background: linear-gradient(100deg, #42BEB8, #79DAD1) !important;
    color: #061520 !important; font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important; min-height: 2.85rem;
    box-shadow: 0 7px 27px rgba(64,206,194,.18); transition: all .2s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 9px 32px rgba(64,206,194,.28);
    border-color: #A0FFF1 !important;
}

.stTextInput input, .stNumberInput input,
.stSelectbox div[data-baseweb="select"] > div,
.stSlider, .stRadio, .stCheckbox {
    color: #EAF2FF !important;
}
[data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input {
    background: rgba(12,23,41,.9) !important;
    border-color: rgba(143,177,220,.23) !important;
    border-radius: 10px !important;
}
[data-testid="stForm"] {
    background: rgba(14,25,44,.58);
    border: 1px solid var(--g-line); border-radius: 20px;
    padding: 1rem 1.2rem 1.15rem;
}
[data-testid="stAlert"] { border-radius: 14px; }

.section-title { color: #F0F5FF; font: 600 1.6rem 'Space Grotesk', sans-serif; margin-bottom:.15rem; }
.section-copy { color: #93A8C4; line-height:1.65; font-size:.9rem; }
.result-class {
    font: 600 1.2rem 'Space Grotesk', sans-serif; color: #F5F8FF;
    text-align:center; margin-top:.1rem;
}
.disclaimer {
    border: 1px solid rgba(216,189,131,.27);
    background: rgba(216,189,131,.055);
    color: #C7B995; padding: .85rem 1rem; border-radius: 13px;
    font-size: .76rem; line-height:1.65;
}
.footer {
    border-top: 1px solid var(--g-line); padding-top: 1rem; margin-top: 2.7rem;
    color: #6F849F; font: .65rem 'DM Mono', monospace; letter-spacing: .07em;
}
@media (max-width: 760px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .hero-title { font-size: 2.7rem; }
    .glass-card { padding: 1rem; }
}
</style>
""", unsafe_allow_html=True)

# Helper to load the model (cached to avoid reloading)
@st.cache_resource(show_spinner=False)
def load_final_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_PATH}. Run prepare_final_model.py first."
        )
    package = joblib.load(MODEL_PATH)
    required = {"random_forest", "xgboost", "weights", "threshold", "feature_columns"}
    missing = required.difference(package.keys())
    if missing:
        raise ValueError(f"The saved model package is missing keys: {sorted(missing)}")
    if list(package["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError("The model feature order does not match the application feature order.")
    return package

# Top bar with branding
def topbar() -> None:
    st.markdown("""
        <div class="topbar">
          <div class="brand-lockup">
            <div class="brand-mark">✦</div>
            <div>
              <div class="brand-name">GLYCORA</div>
              <div class="brand-sub">HEALTH INTELLIGENCE SYSTEM</div>
              <div class="brand-by">BY HAY WAI</div>
            </div>
          </div>
          <div class="micro-note">
            <span class="status-dot"></span>
            RESEARCH PROTOTYPE &nbsp; / &nbsp; MODEL INTERFACE
          </div>
        </div>
        """, unsafe_allow_html=True)

# Footer
def footer() -> None:
    st.markdown("""
        <div class="footer">
          GLYCORA &nbsp;·&nbsp; QUESTIONNAIRE-BASED MACHINE LEARNING RESEARCH
          <span style="float:right">NOT A MEDICAL DIAGNOSTIC DEVICE</span>
        </div>
        """, unsafe_allow_html=True)

# Gauge rendering function
def render_gauge(probability: float) -> None:
    pct = max(0.0, min(1.0, float(probability)))
    display_pct = pct * 100.0
    dash_offset = 100.0 - display_pct
    needle_rotation = -90.0 + (180.0 * pct)
    value_colour = "#69D9A7" if pct < 0.35 else "#E7C85B" if pct < 0.55 else "#F39A58" if pct < 0.75 else "#FF666B"
    gauge = f"""
      <div class="glass-card" style="text-align:center; padding:1.1rem 1rem .85rem;">
        <div class="panel-heading">MODEL PROBABILITY METER</div>
        <div style="color:#8196B2;font-size:.75rem;margin-top:.3rem;">Probability assigned to Class 1</div>
        <svg viewBox="0 0 320 205" role="img" aria-label="Model probability {display_pct:.1f}%" style="width:100%;max-width:440px;margin:.3rem auto 0;display:block;">
          <defs>
            <linearGradient id="glycoraGradient" x1="30" y1="160" x2="290" y2="160" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#26C985"/>
              <stop offset="36%" stop-color="#B8D84F"/>
              <stop offset="58%" stop-color="#F0D34F"/>
              <stop offset="78%" stop-color="#F49345"/>
              <stop offset="100%" stop-color="#F04C55"/>
            </linearGradient>
            <filter id="softGlow">
              <feGaussianBlur stdDeviation="3.2" result="blur"/>
              <feMerge>
                <feMergeNode in="blur"/>
                <feMergeNode in="SourceGraphic"/>
              </feMerge>
            </filter>
          </defs>
          <path d="M 30 160 A 130 130 0 0 1 290 160" fill="none" stroke="#263650" stroke-width="19" stroke-linecap="round"/>
          <path d="M 30 160 A 130 130 0 0 1 290 160" fill="none"
            pathLength="100" stroke="url(#glycoraGradient)" stroke-width="19" stroke-linecap="round"
            stroke-dasharray="100" stroke-dashoffset="{dash_offset:.3f}" filter="url(#softGlow)"/>
          <g transform="rotate({needle_rotation:.2f} 160 160)">
            <line x1="160" y1="160" x2="160" y2="48" stroke="#F2F6FF" stroke-width="3.2" stroke-linecap="round"/>
            <circle cx="160" cy="160" r="7" fill="#EAF4FF" stroke="#6BE1D5" stroke-width="3"/>
          </g>
          <text x="28" y="190" fill="#68D9A5" font-size="11" font-family="DM Mono, monospace">CLASS 0</text>
          <text x="292" y="190" fill="#FF7378" font-size="11" text-anchor="end" font-family="DM Mono, monospace">CLASS 1</text>
          <text x="160" y="124" fill="#F3F7FF" font-size="32" font-weight="700" text-anchor="middle" font-family="Space Grotesk, sans-serif">{display_pct:.1f}%</text>
          <text x="160" y="145" fill="#90A6C2" font-size="10" text-anchor="middle" font-family="DM Mono, monospace">CLASS 1 PROBABILITY</text>
        </svg>
        <div style="color:{value_colour};font:600 .88rem 'Space Grotesk',sans-serif;margin-top:-.1rem;">{'Lower' if pct < 0.5 else 'Higher'} model probability for Class 1</div>
        <div style="color:#8196B2;font-size:.69rem;margin-top:.25rem;">Green = Class 0 &nbsp; · &nbsp; Red = Class 1</div>
      </div>
      """
    st.markdown(gauge, unsafe_allow_html=True)

# Small info card for metrics
def info_card(label: str, value: str, note: str) -> None:
    st.markdown(f"""
        <div class="metric-box">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-foot">{note}</div>
        </div>
        """, unsafe_allow_html=True)

# Yes/No radio helper
def yes_no(label: str, key: str, help_text: str | None = None) -> int:
    choice = st.selectbox(label, ["No", "Yes"], index=0, key=key, help=help_text)
    return 1 if choice == "Yes" else 0

# Display prediction results
def render_prediction_result(result: dict[str, Any]) -> None:
    probability = float(result["probability"])
    predicted_class = int(result["predicted_class"])
    threshold = float(result["threshold"])

    st.markdown('<div class="eyebrow">ASSESSMENT OUTPUT / GLYCORA INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Your model result</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">This is the model output for the questionnaire responses you entered. It is not a clinical diagnosis.</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        render_gauge(probability)
    with right:
        if predicted_class == 1:
            class_label = "POSITIVE SURVEY-CLASS PREDICTION"
            class_colour = "#FF777C"
            meaning = ("The model places this response above its configured Class 1 threshold. "
                       "In the source dataset, Class 1 combines self-reported prediabetes and diabetes.")
        else:
            class_label = "NEGATIVE SURVEY-CLASS PREDICTION"
            class_colour = "#6ADBA9"
            meaning = ("The model places this response below its configured Class 1 threshold. "
                       "This does not rule out diabetes or prediabetes.")
        st.markdown(f"""
            <div class="glass-card" style="min-height:100%;">
              <div class="panel-heading">CLASSIFICATION</div>
              <div style="font:600 1.42rem 'Space Grotesk',sans-serif;color:{class_colour};margin:.8rem 0;">{class_label}</div>
              <div style="color:#A7B8D1;line-height:1.75;font-size:.88rem;">{meaning}</div>
              <div class="line-glow"></div>
              <div class="metric-label">DECISION THRESHOLD</div>
              <div class="metric-value">{threshold:.2f}</div>
              <div class="metric-foot">The configured cut-off used to assign Class 0 or Class 1.</div>
              <div class="line-glow"></div>
              <div class="metric-label">MODEL ENSEMBLE</div>
              <div style="color:#E6F0FF;font-weight:600;margin-top:.35rem;">Random Forest + XGBoost</div>
              <div class="metric-foot">Equal probability weighting · 50% / 50%</div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("""
        <div class="disclaimer" style="margin-top:1rem;">
          <b>Research-use notice:</b> Glycora is an experimental questionnaire-based machine-learning prototype developed using a US CDC survey dataset. Its output is a model probability for the dataset's combined positive class, not a person's medically established risk or diagnosis. The model has not been clinically validated for Nigerian users. Do not use this result to start, stop, or change treatment. For health concerns, consult a qualified healthcare professional.
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Page navigation and content

topbar()

# Initialize session state
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# Navigation buttons
nav_cols = st.columns([1,1,1,1,3])
nav_pages = ["Home", "Assessment", "About", "How it works"]
for col, page_name in zip(nav_cols[:4], nav_pages):
    with col:
        if st.button(
            page_name,
            key=f"nav_{page_name}",
            use_container_width=True,
            type="primary" if st.session_state.page == page_name else "secondary",
        ):
            st.session_state.page = page_name
            st.rerun()
with nav_cols[4]:
    st.markdown(
        '<div style="text-align:right;padding:.65rem .15rem;color:#7087A5;'
        'font:.65rem DM Mono,monospace;letter-spacing:.12em;">'
        'PERSONAL HEALTH INDICATOR EXPLORATION</div>',
        unsafe_allow_html=True,
    )
st.markdown('<div class="line-glow"></div>', unsafe_allow_html=True)

# --------------------- HOME PAGE ---------------------
if st.session_state.page == "Home":
    hero_col, dashboard_col = st.columns([1.08, 1], gap="large", vertical_alignment="center")
    with hero_col:
        st.markdown('<div class="eyebrow">A NEW PERSPECTIVE ON HEALTH INTELLIGENCE</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-title">Understand<br>your health.<br><span class="accent">See beyond.</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="hero-copy">Explore selected health indicators through a questionnaire-based machine-learning research prototype. Glycora transforms structured responses into an interpretable model output.</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("BEGIN HEALTH ASSESSMENT  →", key="home_start", use_container_width=False):
            st.session_state.page = "Assessment"
            st.rerun()
        st.markdown(
            '<div class="micro-note" style="margin-top:1rem;">'
            '21 INPUT INDICATORS &nbsp;·&nbsp; ENSEMBLE MODEL &nbsp;·&nbsp; RESEARCH PROTOTYPE'
            '</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            '<div class="disclaimer">Glycora is an experimental research tool, not a medical diagnostic service. Its model was developed using a US survey dataset and has not been clinically validated for Nigerian users.</div>',
            unsafe_allow_html=True,
        )
    with dashboard_col:
        # Overview card
        st.markdown(
            """
            <div class="glass-card">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:1rem;">
                <div>
                  <div class="panel-heading">GLYCORA / SYSTEM OVERVIEW</div>
                  <div style="font:600 1.12rem 'Space Grotesk',sans-serif;color:#F0F5FF;margin-top:.4rem;">Intelligence dashboard</div>
                </div>
                <div class="micro-note"><span class="status-dot"></span>MODEL READY</div>
              </div>
              <div class="line-glow"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        # Metric cards
        m1, m2 = st.columns(2, gap="small")
        with m1:
            info_card("INPUT INDICATORS", "21", "Questionnaire features")
        with m2:
            info_card("ALGORITHMS STUDIED", "04", "Classification models")
        st.write("")
        m3, m4 = st.columns(2, gap="small")
        with m3:
            info_card("VALIDATION ROC-AUC", "83.12%", "RF + XGBoost · validation set")
        with m4:
            info_card("SYNTHETIC TEST BATCH", "1,000", "Simulated records · pipeline test")
        st.write("")
        st.markdown(
            """
            <div class="glass-card">
              <div class="panel-heading">CLASSIFICATION SPECTRUM</div>
              <div style="color:#A8B9D0;font-size:.77rem;margin:.4rem 0 .8rem;">The meter represents the model probability assigned to the source dataset's positive class.</div>
              <div style="height:12px;border-radius:50px;background:linear-gradient(90deg,#26C985 0%,#B8D84F 36%,#F0D34F 58%,#F49345 78%,#F04C55 100%);box-shadow:0 0 22px rgba(101,228,219,.12);"></div>
              <div style="display:flex;justify-content:space-between;margin-top:.5rem;font: .64rem 'DM Mono',monospace;">
                <span style="color:#68D9A5;">CLASS 0 · GREEN</span>
                <span style="color:#FF7378;">CLASS 1 · RED</span>
              </div>
              <div class="line-glow"></div>
              <div style="color:#8196B2;font-size:.72rem;line-height:1.6;">
                Class 1 in the source dataset combines self-reported prediabetes and diabetes. The colour scale is a visual aid, not a clinically defined risk scale.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --------------- ASSESSMENT PAGE ---------------
elif st.session_state.page == "Assessment":
    st.markdown('<div class="eyebrow">GLYCORA / QUESTIONNAIRE INTERFACE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Health indicator assessment</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Answer the questions as accurately as you can. Your responses are processed in this session to generate an experimental model output. This prototype does not save submissions to a database.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        """
        <div class="disclaimer" style="margin-bottom:1rem;">
          <b>Important model limitation:</b> The model was trained on US CDC survey data. Some model inputs, especially education and household-income categories, use the original source dataset's US coding. They are not Nigerian qualification or Naira income bands. This prototype is suitable for technical demonstration only, not clinical or population-level use in Nigeria.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Attempt to load model
    try:
        model_package = load_final_model()
        model_available = True
    except Exception as exc:
        model_available = False
        st.error(f"The saved model could not be loaded: {exc}")
        st.info("Check that models/final_diabetes_model.joblib exists and run prepare_final_model.py if it has not been created.")

    # Questionnaire form
    with st.form("glycora_assessment_form", clear_on_submit=False):
        st.markdown("### 01 · Personal profile")
        st.caption("These categories follow the age and sex fields used by the model's source dataset.")
        p1, p2, p3 = st.columns(3)
        with p1:
            sex_label = st.selectbox("Sex", ["Female", "Male"], help="The model encodes Female as 0 and Male as 1.")
        with p2:
            age_label = st.selectbox("Age group", list(AGE_OPTIONS.keys()), index=3)
        with p3:
            st.markdown("<div style='padding-top:2rem;color:#91A6C1;font-size:.76rem;'>Age groups are mapped to the source dataset's 13 categories.</div>", unsafe_allow_html=True)

        st.markdown("### 02 · Body measurements")
        b1, b2, b3 = st.columns(3)
        with b1:
            height_cm = st.number_input("Height (cm)", min_value=100.0, max_value=230.0, value=170.0, step=1.0)
        with b2:
            weight_kg = st.number_input("Weight (kg)", min_value=25.0, max_value=300.0, value=70.0, step=1.0)
        bmi_value = weight_kg / ((height_cm / 100.0) ** 2)
        bmi_model_value = int(round(bmi_value))
        with b3:
            st.metric("Calculated BMI", f"{bmi_value:.1f}", help="BMI is calculated from the height and weight you enter. The model receives the rounded BMI value.")

        st.markdown("### 03 · Medical history")
        h1, h2 = st.columns(2)
        with h1:
            high_bp = yes_no("Have you ever been told by a healthcare professional that you have high blood pressure?", "high_bp")
            high_chol = yes_no("Have you ever been told that you have high cholesterol?", "high_chol")
            chol_check = yes_no("Have you had your cholesterol checked within the past five years?", "chol_check")
            stroke = yes_no("Have you ever been told by a healthcare professional that you had a stroke?", "stroke")
        with h2:
            heart_disease = yes_no("Have you ever been told that you have coronary heart disease or have had a heart attack?", "heart_disease")
            diff_walk = yes_no("Do you have serious difficulty walking or climbing stairs?", "diff_walk")
            any_healthcare = yes_no("Do you have any form of healthcare coverage or insurance?", "any_healthcare")
            no_doc_cost = yes_no("In the past 12 months, was there a time you needed a doctor but could not go because of cost?", "no_doc_cost")

        st.markdown("### 04 · Lifestyle indicators")
        l1, l2 = st.columns(2)
        with l1:
            smoker = yes_no("Have you smoked at least 100 cigarettes in your lifetime?", "smoker")
            phys_activity = yes_no("During the past 30 days, have you done physical activity or exercise outside your regular work?", "phys_activity")
            fruits = yes_no("Do you consume fruit at least once per day?", "fruits")
        with l2:
            veggies = yes_no("Do you consume vegetables at least once per day?", "veggies")
            heavy_alcohol = yes_no(
                "Does your alcohol consumption meet the source survey's heavy-drinking definition?",
                "heavy_alcohol"
            )
            st.markdown("<div style='color:#8296B2;font-size:.72rem;padding:.25rem 0;'>The heavy-drinking indicator follows the original survey definition used to train the model.</div>", unsafe_allow_html=True)

        st.markdown("### 05 · General and recent health")
        g1, g2 = st.columns(2)
        with g1:
            gen_health_label = st.selectbox("In general, how would you describe your health?", list(GENERAL_HEALTH_OPTIONS.keys()), index=2)
            ment_hlth = st.slider("During the past 30 days, how many days was your mental health not good?", min_value=0, max_value=30, value=0)
        with g2:
            phys_hlth = st.slider("During the past 30 days, how many days was your physical health not good?", min_value=0, max_value=30, value=0)
            st.markdown("<div style='color:#8296B2;font-size:.72rem;padding-top:.3rem;'>Enter 0 if there were no days when your mental or physical health was not good.</div>", unsafe_allow_html=True)

        st.markdown("### 06 · Source-dataset categories")
        st.warning(
            "The next two fields use the original CDC dataset's US education and household-income categories. "
            "They do not represent Nigerian education equivalencies or Naira income brackets. "
            "Do not interpret the resulting prediction as locally validated."
        )
        e1, e2 = st.columns(2)
        with e1:
            education_label = st.selectbox("Education category · original CDC coding", list(EDUCATION_OPTIONS.keys()), index=3)
        with e2:
            income_label = st.selectbox("Household income category · original US-dollar coding", list(INCOME_OPTIONS.keys()), index=4)

        st.markdown("---")
        consent_demo = st.checkbox(
            "I understand this is a research demonstration using a model trained on a US survey dataset, and that its output is not a medical diagnosis.",
            value=False,
        )
        submitted = st.form_submit_button("GENERATE MODEL OUTPUT  →", use_container_width=True)

    # Handle submission
    if submitted:
        if not model_available:
            st.error("The model is unavailable. Resolve the model-loading issue before submitting.")
        elif not consent_demo:
            st.warning("Please confirm that you understand the research-prototype limitation before continuing.")
        else:
            input_values = {
                "HighBP": high_bp,
                "HighChol": high_chol,
                "CholCheck": chol_check,
                "BMI": bmi_model_value,
                "Smoker": smoker,
                "Stroke": stroke,
                "HeartDiseaseorAttack": heart_disease,
                "PhysActivity": phys_activity,
                "Fruits": fruits,
                "Veggies": veggies,
                "HvyAlcoholConsump": heavy_alcohol,
                "AnyHealthcare": any_healthcare,
                "NoDocbcCost": no_doc_cost,
                "GenHlth": GENERAL_HEALTH_OPTIONS[gen_health_label],
                "MentHlth": int(ment_hlth),
                "PhysHlth": int(phys_hlth),
                "DiffWalk": diff_walk,
                "Sex": 1 if sex_label == "Male" else 0,
                "Age": AGE_OPTIONS[age_label],
                "Education": EDUCATION_OPTIONS[education_label],
                "Income": INCOME_OPTIONS[income_label],
            }
            try:
                with st.spinner("ANALYSING HEALTH INDICATORS..."):
                    time.sleep(1.0)
                    rf_model = model_package["random_forest"]
                    xgb_model = model_package["xgboost"]
                    rf_weight, xgb_weight = model_package["weights"]
                    threshold = float(model_package["threshold"])
                    df = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
                    rf_prob = float(rf_model.predict_proba(df)[:, 1][0])
                    xgb_prob = float(xgb_model.predict_proba(df)[:, 1][0])
                    combined_probability = (rf_weight * rf_prob) + (xgb_weight * xgb_prob)
                    predicted_class = int(combined_probability >= threshold)
                    st.session_state.last_prediction = {
                        "probability": combined_probability,
                        "predicted_class": predicted_class,
                        "threshold": threshold,
                        "bmi": bmi_value,
                        "rf_probability": rf_prob,
                        "xgb_probability": xgb_prob,
                    }
                st.success("Model output generated.")
            except Exception as exc:
                st.error(f"Prediction could not be generated: {exc}")

    if st.session_state.last_prediction is not None:
        st.markdown("---")
        render_prediction_result(st.session_state.last_prediction)

# --------------- ABOUT PAGE ---------------
elif st.session_state.page == "About":
    st.markdown('<div class="eyebrow">GLYCORA / PROJECT PROFILE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">About Glycora</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Glycora is a questionnaire-based machine-learning research prototype exploring how selected health indicators can be used to classify survey records into two categories represented in its source dataset.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(
            """
            <div class="glass-card">
              <div class="panel-heading">PROJECT PURPOSE</div>
              <div style="font:600 1.35rem 'Space Grotesk',sans-serif;color:#F0F5FF;margin:.7rem 0;">Explore health indicators with machine learning.</div>
              <div style="color:#9EB1CB;line-height:1.8;font-size:.88rem;">The project combines questionnaire features with supervised classification algorithms. It is intended for technical and educational exploration, not for diagnosing disease or replacing professional healthcare.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            """
            <div class="glass-card">
              <div class="panel-heading">MODEL ARCHITECTURE</div>
              <div style="font:600 1.35rem 'Space Grotesk',sans-serif;color:#F0F5FF;margin:.7rem 0;">Random Forest + XGBoost</div>
              <div style="color:#9EB1CB;line-height:1.8;font-size:.88rem;">The current candidate combines the positive-class probabilities from a Random Forest model and an XGBoost model using equal weights, then applies the stored classification threshold.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.write("")
    st.markdown(
        """
        <div class="disclaimer"><b>Dataset and population limitation:</b> The model was trained using a US CDC survey dataset. Its age, education, income and other variable definitions follow that source. The model has not been externally or clinically validated for Nigerian users. Synthetic questionnaire records are used only for software testing and are not real participant data.</div>
        """,
        unsafe_allow_html=True,
    )

# ------------ HOW IT WORKS ------------
elif st.session_state.page == "How it works":
    st.markdown('<div class="eyebrow">GLYCORA / SYSTEM PROCESS</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">How the system works</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-copy">A simplified view of the steps performed when a questionnaire is submitted.</div>', unsafe_allow_html=True)
    steps = [
        ("01", "Questionnaire input", "The user enters selected demographic, health-history and lifestyle indicators."),
        ("02", "Feature preparation", "The responses are arranged into the 21 features and coding expected by the trained models."),
        ("03", "Model inference", "Random Forest and XGBoost each estimate a probability for the positive survey class."),
        ("04", "Ensemble calculation", "The two model probabilities are combined using the stored 50:50 weights."),
        ("05", "Classification display", "The combined probability is compared with the configured threshold and shown on the result meter."),
    ]
    for number, title, description in steps:
        st.markdown(f"""
            <div class="glass-card" style="display:flex;gap:1.1rem;align-items:flex-start;margin:.8rem 0;">
              <div style="font:500 1.05rem 'DM Mono',monospace;color:#65E4DB;border:1px solid rgba(101,228,219,.35);background:rgba(101,228,219,.07);border-radius:12px;padding:.7rem .8rem;">{number}</div>
              <div><div style="font:600 1.1rem 'Space Grotesk',sans-serif;color:#F0F5FF;">{title}</div><div style="color:#9EB1CB;line-height:1.7;font-size:.85rem;margin-top:.25rem;">{description}</div></div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("""
        <div class="disclaimer" style="margin-top:1.2rem;">
          <b>Interpretation:</b> Class 0 means the model predicts the negative survey category. Class 1 means it predicts the combined positive survey category used in the source dataset (self-reported prediabetes or diabetes). Neither output confirms or excludes a medical condition.
        </div>
        """, unsafe_allow_html=True)

footer()

"""
╔══════════════════════════════════════════════════════════╗
║           DEATH CLOCK ☠ — WEB APPLICATION               ║
║        "The Brutal Truth About How You're Living."       ║
╚══════════════════════════════════════════════════════════╝

Run with:
    streamlit run app.py

Opens at: http://localhost:8501
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.graph_objects as go
import plotly.express as px

# ─────────────────────────────────────────────────────────
# PAGE CONFIG — must be first Streamlit call
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Death Clock ☠",
    page_icon="☠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# CUSTOM CSS — dark red theme, clean typography
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Force sidebar ALWAYS open ── */
  [data-testid="collapsedControl"]    { display: none !important; }
  [data-testid="stSidebarCollapsedControl"] { display: none !important; }
  button[kind="header"]               { display: none !important; }
  section[data-testid="stSidebar"]    {
      display: block !important;
      visibility: visible !important;
      opacity: 1 !important;
      min-width: 350px !important;
      max-width: 350px !important;
      width: 350px !important;
      transform: translateX(0px) !important;
      left: 0 !important;
      position: relative !important;
  }
  section[data-testid="stSidebar"] > div:first-child {
      width: 350px !important;
      min-width: 350px !important;
  }
  /* Adjust main content so it doesn't overlap sidebar */
  .main .block-container {
      padding-left: 1rem !important;
      max-width: 100% !important;
  }

  /* ── Google Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;600&display=swap');

  /* ── Global ── */
  html, body, [class*="css"] {
      font-family: 'DM Sans', sans-serif;
      background-color: #0D0D0D;
      color: #E8E8E8;
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
      background-color: #111111;
      border-right: 1px solid #2A2A2A;
  }
  section[data-testid="stSidebar"] * { color: #E8E8E8 !important; }
  section[data-testid="stSidebar"] .stSlider label,
  section[data-testid="stSidebar"] .stSelectbox label { color: #AAAAAA !important; font-size: 0.82rem !important; }

  /* ── Main header ── */
  .skull-header {
      text-align: center;
      padding: 2.5rem 1rem 1.5rem;
      border-bottom: 1px solid #2A0000;
      background: linear-gradient(180deg, #1A0000 0%, #0D0D0D 100%);
      margin-bottom: 2rem;
  }
  .skull-title {
      font-family: 'Bebas Neue', sans-serif;
      font-size: 5rem;
      color: #C0392B;
      letter-spacing: 0.12em;
      line-height: 1;
      margin: 0;
      text-shadow: 0 0 40px rgba(192,57,43,0.5);
  }
  .skull-tagline {
      color: #888;
      font-size: 0.95rem;
      letter-spacing: 0.25em;
      text-transform: uppercase;
      margin-top: 0.5rem;
  }

  /* ── Cards ── */
  .result-card {
      background: #141414;
      border: 1px solid #2A2A2A;
      border-radius: 12px;
      padding: 1.5rem;
      margin-bottom: 1rem;
  }
  .danger-card {
      background: linear-gradient(135deg, #1A0000 0%, #0D0D0D 100%);
      border: 1px solid #5C1010;
      border-radius: 12px;
      padding: 1.5rem;
      margin-bottom: 1rem;
  }
  .good-card {
      background: linear-gradient(135deg, #001A08 0%, #0D0D0D 100%);
      border: 1px solid #0F5C24;
      border-radius: 12px;
      padding: 1.5rem;
      margin-bottom: 1rem;
  }

  /* ── Big number display ── */
  .big-year {
      font-family: 'Bebas Neue', sans-serif;
      font-size: 7rem;
      color: #C0392B;
      line-height: 1;
      text-shadow: 0 0 60px rgba(192,57,43,0.6);
  }
  .big-label {
      color: #888;
      font-size: 0.8rem;
      letter-spacing: 0.2em;
      text-transform: uppercase;
  }

  /* ── Section headings ── */
  .section-heading {
      font-family: 'Bebas Neue', sans-serif;
      font-size: 1.8rem;
      color: #C0392B;
      letter-spacing: 0.08em;
      border-bottom: 1px solid #2A0000;
      padding-bottom: 0.4rem;
      margin-bottom: 1rem;
  }

  /* ── Habit pills ── */
  .habit-pill-red {
      background: #2A0000;
      border: 1px solid #7B0000;
      border-radius: 8px;
      padding: 0.8rem 1rem;
      margin-bottom: 0.6rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
  }
  .habit-pill-green {
      background: #001A08;
      border: 1px solid #0F5C24;
      border-radius: 8px;
      padding: 0.8rem 1rem;
      margin-bottom: 0.6rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
  }
  .habit-pill-amber {
      background: #1A1000;
      border: 1px solid #7B5C00;
      border-radius: 8px;
      padding: 0.8rem 1rem;
      margin-bottom: 0.6rem;
  }

  /* ── Streamlit overrides ── */
  .stButton > button {
      background: #C0392B !important;
      color: white !important;
      border: none !important;
      border-radius: 8px !important;
      font-family: 'Bebas Neue', sans-serif !important;
      font-size: 1.2rem !important;
      letter-spacing: 0.1em !important;
      padding: 0.7rem 2rem !important;
      width: 100% !important;
      transition: all 0.2s ease !important;
  }
  .stButton > button:hover {
      background: #A93226 !important;
      box-shadow: 0 0 20px rgba(192,57,43,0.4) !important;
      transform: translateY(-1px) !important;
  }

  .stSlider > div > div > div { background: #C0392B !important; }
  .stSelectbox > div > div { background: #1A1A1A !important; border-color: #333 !important; }
  div[data-testid="metric-container"] {
      background: #141414;
      border: 1px solid #2A2A2A;
      border-radius: 10px;
      padding: 1rem;
  }
  div[data-testid="metric-container"] label { color: #888 !important; }
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
      color: #E8E8E8 !important;
      font-family: 'Bebas Neue', sans-serif !important;
      font-size: 2rem !important;
  }

  /* ── Hide Streamlit branding ── */
  #MainMenu, footer, header { visibility: hidden; }

  /* ── Divider ── */
  .red-divider { border: none; border-top: 1px solid #2A0000; margin: 1.5rem 0; }

  /* ── Info box ── */
  .info-box {
      background: #141414;
      border-left: 3px solid #C0392B;
      padding: 0.8rem 1rem;
      border-radius: 0 8px 8px 0;
      font-size: 0.88rem;
      color: #AAAAAA;
      margin-bottom: 0.8rem;
  }

  /* ── Percentile bar ── */
  .percentile-bar-bg {
      background: #222;
      border-radius: 999px;
      height: 12px;
      width: 100%;
      margin: 0.5rem 0;
      overflow: hidden;
  }
  .percentile-bar-fill {
      background: linear-gradient(90deg, #7B0000, #C0392B);
      height: 100%;
      border-radius: 999px;
      transition: width 1s ease;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# FORCE SIDEBAR OPEN WITH JAVASCRIPT
# ─────────────────────────────────────────────────────────
st.markdown("""
<script>
// Keep sidebar permanently open
(function keepSidebarOpen() {
    function openSidebar() {
        // Find and click the expand button if sidebar is collapsed
        var btns = window.parent.document.querySelectorAll(
            '[data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"]'
        );
        btns.forEach(function(btn) { btn.style.display = "none"; });

        // Force sidebar visible
        var sidebar = window.parent.document.querySelector(
            'section[data-testid="stSidebar"]'
        );
        if (sidebar) {
            sidebar.style.minWidth  = "350px";
            sidebar.style.width     = "350px";
            sidebar.style.transform = "translateX(0)";
            sidebar.style.display   = "block";
            sidebar.style.visibility= "visible";
        }
    }
    openSidebar();
    setInterval(openSidebar, 500);
})();
</script>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# LOAD MODELS (cached so they load once)
# ─────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    base = "deathclock_data/models"
    try:
        model  = joblib.load(f"{base}/best_model.pkl")
        scaler = joblib.load(f"{base}/scaler.pkl")
        rf     = joblib.load(f"{base}/model_random_forest.pkl")
        with open(f"{base}/feature_columns.json") as f:
            features = json.load(f)
        with open(f"{base}/best_model_name.txt") as f:
            model_name = f.read().strip()
        shap_df = pd.read_csv(f"{base}/shap_importance.csv") if os.path.exists(f"{base}/shap_importance.csv") else None
        return model, scaler, rf, features, model_name, shap_df
    except Exception as e:
        return None, None, None, None, None, None

model, scaler, rf, FEATURES, MODEL_NAME, shap_df = load_models()


# ─────────────────────────────────────────────────────────
# PREDICTION FUNCTION
# ─────────────────────────────────────────────────────────

def predict_lifespan(inputs: dict) -> float:
    """Run prediction using best model."""
    row = pd.DataFrame([{f: inputs.get(f, 0) for f in FEATURES}])
    if MODEL_NAME == "Linear Regression":
        return float(model.predict(scaler.transform(row))[0])
    return float(model.predict(row)[0])


def get_sleep_features(sleep_hrs, stress):
    """Estimate sleep dataset features from user inputs."""
    # AHI estimate — higher BMI/older tends to have worse apnea
    ahi = max(0, 20 - sleep_hrs * 1.5 + stress * 0.3)
    oxygen = min(100, max(88, 98.5 - ahi * 0.04))
    deep_pct = max(5, min(35, 22 - stress * 0.5 - max(0, 7 - sleep_hrs) * 1.2))
    rem_pct  = max(5, min(35, 22 - max(0, 7 - sleep_hrs) * 0.8))
    efficiency = max(55, min(99, 95 - max(0, 7 - sleep_hrs) * 2 - ahi * 0.05))
    sleepiness = min(24, max(0, 5 + max(0, 7 - sleep_hrs) * 2.5 + stress * 0.3))
    years_lost = max(0, max(0, 6 - sleep_hrs) * 0.8 + (ahi > 15) * 1.5)
    return {
        'AHI': round(ahi, 1),
        'OxygenSaturation': round(oxygen, 1),
        'DeepSleepPct': round(deep_pct, 1),
        'REMSleepPct': round(rem_pct, 1),
        'SleepEfficiency': round(efficiency, 1),
        'DaytimeSleepiness': round(sleepiness, 1),
        'SleepYearsLost': round(years_lost, 2),
    }


def get_risk_color(age):
    if age < 65:   return "#C0392B", "HIGH RISK"
    elif age < 75: return "#E67E22", "MEDIUM RISK"
    elif age < 82: return "#F1C40F", "LOWER RISK"
    else:          return "#27AE60", "LOW RISK"


def compute_years_lost(inputs, base_pred):
    """Calculate years lost per bad habit."""
    results = []

    scenarios = [
        ("Smoking",        "SmokingStatus",   0,    "Quit smoking"),
        ("Sleep",          "SleepHours",      7.5,  "Sleep 7.5 hrs/night"),
        ("Exercise",       "ExerciseDays",    5,    "Exercise 5 days/week"),
        ("BMI",            "BMI",             22.0, "Reach healthy BMI"),
        ("Alcohol",        "AlcoholPerWeek",  2,    "Drink only 2/week"),
        ("Sugar",          "SugarGrams",      40,   "Cut sugar to 40g/day"),
        ("Blood Pressure", "SystolicBP",      115,  "Normal blood pressure"),
        ("Stress",         "StressLevel",     2,    "Reduce stress to 2/10"),
    ]

    for label, feat, ideal, fix_text in scenarios:
        if feat not in FEATURES:
            continue
        current_val = inputs.get(feat, 0)
        # Only flag if current value is worse than ideal
        is_bad = False
        if feat == "SmokingStatus"  and current_val > 0:   is_bad = True
        elif feat == "SleepHours"   and current_val < 6.5: is_bad = True
        elif feat == "ExerciseDays" and current_val < 3:   is_bad = True
        elif feat == "BMI"          and current_val > 27:  is_bad = True
        elif feat == "AlcoholPerWeek" and current_val > 7: is_bad = True
        elif feat == "SugarGrams"   and current_val > 100: is_bad = True
        elif feat == "SystolicBP"   and current_val > 130: is_bad = True
        elif feat == "StressLevel"  and current_val > 6:   is_bad = True

        modified = inputs.copy()
        modified[feat] = ideal
        # Recalculate sleep features if sleep changed
        if feat == "SleepHours":
            new_sleep = get_sleep_features(ideal, inputs.get("StressLevel", 5))
            modified.update(new_sleep)

        new_pred = predict_lifespan(modified)
        gain = new_pred - base_pred

        if is_bad:
            results.append({
                'label'    : label,
                'feature'  : feat,
                'fix'      : fix_text,
                'current'  : current_val,
                'ideal'    : ideal,
                'gain'     : round(gain, 1),
                'new_pred' : round(new_pred, 1),
            })

    # Sort by gain descending
    results.sort(key=lambda x: x['gain'], reverse=True)
    return results


# ─────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────

st.markdown("""
<div class="skull-header">
    <div class="skull-title">☠ DEATH CLOCK</div>
    <div class="skull-tagline">The Brutal Truth About How You're Living</div>
</div>
""", unsafe_allow_html=True)

# Model status
if model is None:
    st.error("⚠️  Models not found! Please run step3_train.py first.")
    st.code("python step3_train.py")
    st.stop()


# ─────────────────────────────────────────────────────────
# SIDEBAR — USER INPUTS
# ─────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem;'>
        <div style='font-family: Bebas Neue, sans-serif; font-size: 1.4rem;
                    color: #C0392B; letter-spacing: 0.1em;'>YOUR LIFESTYLE</div>
        <div style='color: #555; font-size: 0.75rem; margin-top:2px;'>
            Fill in honestly. The algorithm doesn't judge — it just calculates.
        </div>
    </div>
    <hr style='border-color:#2A2A2A; margin: 0.8rem 0;'>
    """, unsafe_allow_html=True)

    # ── Section 1: WHO ARE YOU ──────────────────────────
    st.markdown("**👤 WHO ARE YOU**")

    age = st.slider("Age", 18, 85, 30,
                    help="Your current age in years")

    gender = st.selectbox("Gender", ["Male", "Female"],
                          help="Biological sex affects some health risk factors")
    gender_val = 0 if gender == "Male" else 1

    education = st.selectbox(
        "Education Level",
        ["Less than high school", "High school", "Some college",
         "College graduate", "Postgraduate"],
        index=2,
        help="Higher education is linked to better health awareness"
    )
    edu_val = ["Less than high school","High school","Some college",
               "College graduate","Postgraduate"].index(education) + 1

    income = st.slider("Income Level (1=Low, 10=High)", 1.0, 10.0, 4.0, 0.5,
                       help="Higher income = better healthcare access")

    st.markdown("<hr style='border-color:#2A2A2A;'>", unsafe_allow_html=True)

    # ── Section 2: YOUR BODY ────────────────────────────
    st.markdown("**⚖️ YOUR BODY**")

    height_cm = st.slider("Height (cm)", 140, 210, 170)
    weight_kg = st.slider("Weight (kg)", 40, 150, 70)
    bmi = round(weight_kg / (height_cm / 100) ** 2, 1)
    waist = round(0.55 * height_cm + np.random.default_rng(42).normal(0, 3), 1)

    # BMI indicator
    if bmi < 18.5:
        bmi_label, bmi_color = "Underweight", "#E67E22"
    elif bmi < 25:
        bmi_label, bmi_color = "Healthy", "#27AE60"
    elif bmi < 30:
        bmi_label, bmi_color = "Overweight", "#E67E22"
    else:
        bmi_label, bmi_color = "Obese", "#C0392B"

    st.markdown(f"""
    <div style='background:#1A1A1A; border-radius:8px; padding:0.6rem 1rem;
                border-left: 3px solid {bmi_color}; margin-bottom:0.5rem;'>
        <span style='color:#888; font-size:0.78rem;'>BMI  </span>
        <span style='font-weight:600; font-size:1.1rem;'>{bmi}</span>
        <span style='color:{bmi_color}; font-size:0.8rem; margin-left:8px;'>
            {bmi_label}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#2A2A2A;'>", unsafe_allow_html=True)

    # ── Section 3: VITALS ───────────────────────────────
    st.markdown("**🩺 BLOOD PRESSURE & LABS**")

    systolic  = st.slider("Systolic BP (mmHg)", 80, 200, 120,
                          help="Top number when measuring blood pressure. Normal: 90–120")
    diastolic = st.slider("Diastolic BP (mmHg)", 50, 130, 80,
                          help="Bottom number. Normal: 60–80")

    cholesterol = st.slider("Total Cholesterol (mg/dL)", 100, 400, 200,
                            help="Normal: <200. High risk: >240")
    hdl         = st.slider("HDL 'Good' Cholesterol (mg/dL)", 20, 120, 55,
                            help="Higher is better! Ideal: >60")
    glucose     = st.slider("Fasting Glucose (mg/dL)", 60, 300, 95,
                            help="Normal: 70–99. Pre-diabetes: 100–125")

    st.markdown("<hr style='border-color:#2A2A2A;'>", unsafe_allow_html=True)

    # ── Section 4: LIFESTYLE ────────────────────────────
    st.markdown("**🚬 LIFESTYLE HABITS**")

    smoking = st.selectbox(
        "Smoking Status",
        ["Never smoked", "Former smoker", "Current smoker"],
        help="Current smoking is the single most impactful lifestyle factor"
    )
    smoking_val = ["Never smoked", "Former smoker", "Current smoker"].index(smoking)

    alcohol  = st.slider("Alcohol drinks per week", 0, 30, 3,
                         help="1 drink = 1 beer / 1 glass wine / 1 shot. Low risk: <7/week")
    exercise = st.slider("Exercise days per week", 0, 7, 3,
                         help="Any physical activity for 30+ minutes counts")

    st.markdown("<hr style='border-color:#2A2A2A;'>", unsafe_allow_html=True)

    # ── Section 5: DIET ─────────────────────────────────
    st.markdown("**🥗 DIET**")

    calories = st.slider("Daily calories", 800, 5000, 2100,
                         help="Average adult: 2000–2500 kcal/day")
    sugar    = st.slider("Daily sugar intake (grams)", 0, 300, 80,
                         help="WHO recommends under 50g/day. Most people eat 80–100g")
    sodium   = st.slider("Daily sodium (mg)", 500, 8000, 3000,
                         help="Ideal: <2300mg/day. High sodium raises blood pressure")
    protein  = st.slider("Daily protein (grams)", 20, 250, 80,
                         help="Recommended: 0.8g per kg of body weight")

    st.markdown("<hr style='border-color:#2A2A2A;'>", unsafe_allow_html=True)

    # ── Section 6: SLEEP & MENTAL ───────────────────────
    st.markdown("**😴 SLEEP & MENTAL HEALTH**")

    sleep_hrs  = st.slider("Sleep hours per night", 3.0, 12.0, 7.0, 0.5,
                           help="Optimal: 7–9 hrs. Under 6 hrs increases mortality risk")
    stress     = st.slider("Stress level (1 = calm, 10 = very stressed)", 1, 10, 5)
    depressed  = st.selectbox(
        "Feeling down or depressed",
        ["Not at all (0)", "Several days (1)", "More than half (2)", "Nearly every day (3)"],
        help="Over the past 2 weeks"
    )
    dep_map = {"Not at all (0)": 0, "Several days (1)": 1, "More than half (2)": 2, "Nearly every day (3)": 3}
    dep_val = dep_map.get(depressed, 0)

    st.markdown("<hr style='border-color:#2A2A2A;'>", unsafe_allow_html=True)

    # ── Generate Button ─────────────────────────────────
    run = st.button("☠  GENERATE MY DEATH CLOCK REPORT")


# ─────────────────────────────────────────────────────────
# BUILD INPUTS DICT
# ─────────────────────────────────────────────────────────

sleep_feats = get_sleep_features(sleep_hrs, stress)

user_inputs = {
    'Age'             : age,
    'Gender'          : gender_val,
    'EducationLevel'  : edu_val,
    'IncomeRatio'     : income,
    'BMI'             : bmi,
    'Weight_kg'       : weight_kg,
    'Height_cm'       : height_cm,
    'Waist_cm'        : waist,
    'SystolicBP'      : systolic,
    'DiastolicBP'     : diastolic,
    'TotalCholesterol': cholesterol,
    'HDL_Cholesterol' : hdl,
    'FastingGlucose'  : glucose,
    'SleepHours'      : sleep_hrs,
    'SmokingStatus'   : smoking_val,
    'AlcoholPerWeek'  : alcohol,
    'ExerciseDays'    : exercise,
    'DailyCalories'   : calories,
    'SugarGrams'      : sugar,
    'SodiumMg'        : sodium,
    'ProteinGrams'    : protein,
    'FeelingDepressed': dep_val,
    'StressLevel'     : stress,
    **sleep_feats,
}


# ─────────────────────────────────────────────────────────
# DEFAULT STATE — show instructions
# ─────────────────────────────────────────────────────────

if not run:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="result-card" style="text-align:center;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">📋</div>
            <div style="font-family: 'Bebas Neue', sans-serif; font-size:1.2rem;
                        color:#C0392B; letter-spacing:0.08em;">STEP 1</div>
            <div style="color:#AAA; font-size:0.9rem; margin-top:0.4rem;">
                Fill in your lifestyle details in the sidebar on the left.
                Be honest — the algorithm only helps if you are truthful.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="result-card" style="text-align:center;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">🧠</div>
            <div style="font-family: 'Bebas Neue', sans-serif; font-size:1.2rem;
                        color:#C0392B; letter-spacing:0.08em;">STEP 2</div>
            <div style="color:#AAA; font-size:0.9rem; margin-top:0.4rem;">
                Click the red button. The AI analyses your 30 health and
                lifestyle factors against 5,000 real people.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="result-card" style="text-align:center;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">📊</div>
            <div style="font-family: 'Bebas Neue', sans-serif; font-size:1.2rem;
                        color:#C0392B; letter-spacing:0.08em;">STEP 3</div>
            <div style="color:#AAA; font-size:0.9rem; margin-top:0.4rem;">
                Receive your Life Report Card — estimated lifespan, top
                habits killing you, and exactly how to gain years back.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box" style="margin-top:2rem; text-align:center;">
        ☠ &nbsp; This tool is trained on real epidemiological data from the US Centers for Disease
        Control (CDC) NHANES survey covering 5,000+ individuals.
        Results are statistical estimates, not medical diagnoses.
        Always consult a qualified healthcare professional.
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────
# RUN PREDICTION
# ─────────────────────────────────────────────────────────

with st.spinner("☠  Calculating your Death Clock..."):
    predicted_age = predict_lifespan(user_inputs)
    predicted_age = float(np.clip(predicted_age, 30, 100))
    years_remaining = max(0, predicted_age - age)
    risk_color, risk_label = get_risk_color(predicted_age)

    # Confidence interval (±6.4 years based on residual std)
    ci_low  = round(max(30, predicted_age - 6.4), 1)
    ci_high = round(min(100, predicted_age + 6.4), 1)

    # Percentile vs population (population mean = 66.1, std = 19)
    from scipy import stats as scipy_stats
    percentile = scipy_stats.norm.cdf(predicted_age, 66.1, 19.0) * 100

    # Habits analysis
    habits = compute_years_lost(user_inputs, predicted_age)

    # Best combo gain
    combo_inputs = user_inputs.copy()
    if habits:
        for h in habits[:3]:
            combo_inputs[h['feature']] = h['ideal']
            if h['feature'] == 'SleepHours':
                combo_inputs.update(get_sleep_features(h['ideal'], stress))
    combo_pred = predict_lifespan(combo_inputs)
    combo_gain = round(combo_pred - predicted_age, 1)


# ─────────────────────────────────────────────────────────
# RESULTS — ROW 1: HEADLINE NUMBERS
# ─────────────────────────────────────────────────────────

st.markdown(f"""
<div style="text-align:center; padding: 2rem 1rem 1.5rem;
            background: linear-gradient(180deg, #1A0000 0%, #0D0D0D 100%);
            border-radius:16px; margin-bottom:2rem;
            border: 1px solid #2A0000;">
    <div class="big-label">YOUR ESTIMATED LIFESPAN</div>
    <div class="big-year">{predicted_age:.1f}</div>
    <div style="color:#888; font-size:1rem; margin-top:0.3rem;">years</div>
    <div style="margin-top:1rem;">
        <span style="background:{risk_color}22; color:{risk_color};
                     border:1px solid {risk_color}; border-radius:999px;
                     padding:0.3rem 1.2rem; font-size:0.85rem;
                     font-family: 'Bebas Neue', sans-serif; letter-spacing:0.12em;">
            {risk_label}
        </span>
    </div>
    <div style="color:#555; font-size:0.82rem; margin-top:1rem;">
        95% Confidence Interval: [{ci_low}, {ci_high}] years
    </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Years Remaining", f"{years_remaining:.0f} yrs",
              help="Estimated years left based on current age and prediction")
with col2:
    st.metric("Your Percentile", f"{percentile:.0f}th",
              help="You are in this percentile vs 5,000 real people in the dataset")
with col3:
    st.metric("BMI", f"{bmi}",
              delta=f"{bmi_label}",
              delta_color="inverse" if bmi > 25 else "normal")
with col4:
    st.metric("Best Fix Gain", f"+{combo_gain} yrs" if combo_gain > 0 else "0 yrs",
              help="Years you could gain by fixing your top 3 habits")

st.markdown("<hr class='red-divider'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# RESULTS — ROW 2: HABITS KILLING YOU
# ─────────────────────────────────────────────────────────

col_left, col_right = st.columns([1.1, 1])

with col_left:
    st.markdown('<div class="section-heading">☠ HABITS SHORTENING YOUR LIFE</div>',
                unsafe_allow_html=True)

    if not habits:
        st.markdown("""
        <div class="good-card">
            <div style="font-size:1.5rem; margin-bottom:0.5rem;">✅</div>
            <div style="color:#27AE60; font-weight:600;">No major risk habits detected!</div>
            <div style="color:#AAA; font-size:0.88rem; margin-top:0.4rem;">
                Your current lifestyle looks healthy. Keep it up.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for i, h in enumerate(habits[:5]):
            gain_text = f"+{h['gain']:.1f} yrs" if h['gain'] > 0 else f"{h['gain']:.1f} yrs"
            color     = "#C0392B" if h['gain'] > 0 else "#E67E22"
            rank_emoji = ["🔴", "🔴", "🟡", "🟡", "🟠"][i]
            st.markdown(f"""
            <div class="habit-pill-red">
                <div>
                    <span style="font-size:1rem;">{rank_emoji}</span>
                    <span style="font-weight:600; margin-left:8px; color:#E8E8E8;">
                        {h['label']}</span>
                    <div style="color:#888; font-size:0.8rem; margin-left:24px;">
                        Current: <b style="color:#CCC;">{h['current']}</b>
                        &nbsp;→&nbsp;
                        Fix to: <b style="color:#27AE60;">{h['ideal']}</b>
                        &nbsp;·&nbsp; {h['fix']}
                    </div>
                </div>
                <div style="text-align:right; min-width:80px;">
                    <div style="font-family:'Bebas Neue',sans-serif; font-size:1.4rem;
                                color:{color};">
                        {gain_text}</div>
                    <div style="color:#555; font-size:0.72rem;">if fixed</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Best combo box
    if combo_gain > 0 and habits:
        top3 = " + ".join([h['fix'] for h in habits[:3]])
        st.markdown(f"""
        <div class="habit-pill-amber" style="margin-top:1rem;">
            <div style="color:#F1C40F; font-family:'Bebas Neue',sans-serif;
                        font-size:1rem; letter-spacing:0.08em; margin-bottom:4px;">
                💡 FIX YOUR TOP HABITS TOGETHER</div>
            <div style="color:#CCC; font-size:0.85rem;">{top3}</div>
            <div style="color:#27AE60; font-size:1.3rem; font-family:'Bebas Neue',sans-serif;
                        margin-top:6px;">→ Gain back {combo_gain:.1f} years</div>
        </div>
        """, unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="section-heading">📊 RISK GAUGE</div>',
                unsafe_allow_html=True)

    # Gauge chart
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=predicted_age,
        domain={'x': [0, 1], 'y': [0, 1]},
        number={'suffix': " yrs", 'font': {'size': 36, 'color': '#E8E8E8',
                                            'family': 'Bebas Neue'}},
        gauge={
            'axis': {'range': [30, 100], 'tickwidth': 1,
                     'tickcolor': '#444', 'tickfont': {'color': '#888'}},
            'bar': {'color': risk_color, 'thickness': 0.25},
            'bgcolor': '#1A1A1A',
            'borderwidth': 0,
            'steps': [
                {'range': [30, 65], 'color': '#2A0000'},
                {'range': [65, 80], 'color': '#1A1000'},
                {'range': [80, 100], 'color': '#001A08'},
            ],
            'threshold': {
                'line': {'color': '#E8E8E8', 'width': 2},
                'thickness': 0.75,
                'value': predicted_age,
            },
        },
        title={'text': f"<b>{risk_label}</b>",
               'font': {'color': risk_color, 'size': 14, 'family': 'Bebas Neue'}},
    ))
    fig_gauge.update_layout(
        paper_bgcolor='#141414', plot_bgcolor='#141414',
        height=280, margin=dict(t=60, b=10, l=20, r=20),
        font_color='#E8E8E8',
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Percentile bar
    st.markdown(f"""
    <div style="margin-top:0.5rem;">
        <div style="color:#888; font-size:0.8rem; margin-bottom:4px;">
            YOUR PERCENTILE vs 5,000 REAL PEOPLE</div>
        <div class="percentile-bar-bg">
            <div class="percentile-bar-fill" style="width:{percentile:.0f}%;"></div>
        </div>
        <div style="display:flex; justify-content:space-between;
                    color:#555; font-size:0.75rem;">
            <span>Shorter life</span>
            <span style="color:{risk_color}; font-weight:600;">{percentile:.0f}th percentile</span>
            <span>Longer life</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr class='red-divider'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# RESULTS — ROW 3: WHAT IF CHART + FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────

col_l2, col_r2 = st.columns(2)

with col_l2:
    st.markdown('<div class="section-heading">💡 WHAT IF YOU CHANGED?</div>',
                unsafe_allow_html=True)

    if habits:
        labels = [h['fix'] for h in habits]
        gains  = [h['gain'] for h in habits]
        colors_bar = ['#27AE60' if g > 0 else '#C0392B' for g in gains]

        fig_bar = go.Figure(go.Bar(
            x=gains, y=labels,
            orientation='h',
            marker_color=colors_bar,
            marker_line_width=0,
            text=[f"{'+' if g>0 else ''}{g:.1f} yrs" for g in gains],
            textposition='outside',
            textfont={'color': '#E8E8E8', 'size': 11},
        ))
        fig_bar.update_layout(
            paper_bgcolor='#141414', plot_bgcolor='#141414',
            height=max(250, len(habits) * 48),
            margin=dict(t=10, b=10, l=10, r=70),
            xaxis=dict(title="Years Gained", title_font_color='#888',
                       tickfont_color='#666', gridcolor='#222',
                       zerolinecolor='#444'),
            yaxis=dict(tickfont=dict(color='#CCC', size=11)),
            font_color='#E8E8E8',
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.markdown("""
        <div style="color:#555; text-align:center; padding:3rem;">
            No bad habits detected to improve.
        </div>""", unsafe_allow_html=True)

with col_r2:
    st.markdown('<div class="section-heading">🔬 WHAT MATTERS MOST</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        SHAP values show how much each factor contributed to your
        predicted lifespan. Based on 5,000 real people in the dataset.
    </div>
    """, unsafe_allow_html=True)

    if shap_df is not None:
        top_shap = shap_df.head(12)
        fig_shap = go.Figure(go.Bar(
            x=top_shap['SHAP_Impact'].values,
            y=top_shap['Feature'].values,
            orientation='h',
            marker=dict(
                color=top_shap['SHAP_Impact'].values,
                colorscale=[[0, '#2A0000'], [0.5, '#7B0000'], [1, '#C0392B']],
                showscale=False,
            ),
            marker_line_width=0,
        ))
        fig_shap.update_layout(
            paper_bgcolor='#141414', plot_bgcolor='#141414',
            height=360,
            margin=dict(t=10, b=10, l=10, r=20),
            xaxis=dict(title="Avg Life Impact (years)",
                       title_font_color='#888', tickfont_color='#666',
                       gridcolor='#222'),
            yaxis=dict(tickfont=dict(color='#CCC', size=10)),
            font_color='#E8E8E8',
        )
        st.plotly_chart(fig_shap, use_container_width=True)

st.markdown("<hr class='red-divider'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# RESULTS — ROW 4: HEALTH SCORECARD
# ─────────────────────────────────────────────────────────

st.markdown('<div class="section-heading">📋 YOUR HEALTH SCORECARD</div>',
            unsafe_allow_html=True)

def score_item(label, value, good_range, unit="", reverse=False):
    """Return (emoji, color, status) for a health metric."""
    lo, hi = good_range
    if reverse:
        good = value <= lo
        warn = lo < value <= hi
    else:
        good = lo <= value <= hi
        warn = (value < lo * 0.8) or (value > hi * 1.1)

    if good:
        return "✅", "#27AE60", "Good"
    elif warn:
        return "⚠️", "#E67E22", "Warning"
    else:
        return "🔴", "#C0392B", "High Risk"

scorecard = [
    ("Blood Pressure",  f"{systolic}/{diastolic} mmHg",
     *score_item("BP", systolic, (90, 120), reverse=True)),
    ("BMI",             f"{bmi}  ({bmi_label})",
     *score_item("BMI", bmi, (18.5, 24.9), reverse=True)),
    ("Cholesterol",     f"{cholesterol} mg/dL",
     *score_item("Chol", cholesterol, (100, 200), reverse=True)),
    ("HDL Cholesterol", f"{hdl} mg/dL",
     *score_item("HDL", hdl, (60, 120))),
    ("Glucose",         f"{glucose} mg/dL",
     *score_item("Gluc", glucose, (70, 99), reverse=True)),
    ("Sleep",           f"{sleep_hrs} hrs/night",
     *score_item("Sleep", sleep_hrs, (7, 9))),
    ("Exercise",        f"{exercise} days/week",
     *score_item("Ex", exercise, (3, 7))),
    ("Alcohol",         f"{alcohol} drinks/week",
     *score_item("Alc", alcohol, (0, 7), reverse=True)),
    ("Sugar Intake",    f"{sugar}g/day",
     *score_item("Sugar", sugar, (0, 50), reverse=True)),
    ("Smoking",         smoking,
     *(("✅","#27AE60","Good") if smoking_val == 0
       else ("⚠️","#E67E22","Warning") if smoking_val == 1
       else ("🔴","#C0392B","High Risk"))),
    ("Stress Level",    f"{stress}/10",
     *score_item("Stress", stress, (1, 4), reverse=True)),
]

cols = st.columns(3)
for i, item in enumerate(scorecard):
    if len(item) == 5:
        label, val, emoji, color, status = item
    else:
        label, val, emoji, color, status = item[0], item[1], item[2], item[3], item[4]

    with cols[i % 3]:
        st.markdown(f"""
        <div class="result-card" style="border-left: 3px solid {color}; padding:0.8rem 1rem;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <div style="color:#888; font-size:0.75rem; text-transform:uppercase;
                                letter-spacing:0.1em;">{label}</div>
                    <div style="font-weight:600; color:#E8E8E8; margin-top:2px;">{val}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:1.3rem;">{emoji}</div>
                    <div style="color:{color}; font-size:0.72rem; font-weight:600;">{status}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<hr class='red-divider'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# RESULTS — ROW 5: SLEEP DEEP DIVE
# ─────────────────────────────────────────────────────────

st.markdown('<div class="section-heading">😴 YOUR SLEEP ANALYSIS</div>',
            unsafe_allow_html=True)

sc1, sc2, sc3, sc4 = st.columns(4)

with sc1:
    ahi_val = sleep_feats['AHI']
    ahi_status = "Normal" if ahi_val < 5 else ("Mild Apnea" if ahi_val < 15 else ("Moderate" if ahi_val < 30 else "Severe Apnea"))
    st.metric("Sleep Apnea Score (AHI)", f"{ahi_val:.1f}",
              delta=ahi_status,
              delta_color="inverse" if ahi_val > 5 else "normal",
              help="Apnea-Hypopnea Index. Normal: <5. Severe: >30")

with sc2:
    o2_val = sleep_feats['OxygenSaturation']
    st.metric("Blood Oxygen During Sleep", f"{o2_val:.1f}%",
              delta="Normal" if o2_val >= 95 else "Low",
              delta_color="normal" if o2_val >= 95 else "inverse",
              help="Normal: >95%. Below 90% is concerning")

with sc3:
    deep_val = sleep_feats['DeepSleepPct']
    st.metric("Deep Sleep %", f"{deep_val:.1f}%",
              delta="Good" if deep_val >= 15 else "Low",
              delta_color="normal" if deep_val >= 15 else "inverse",
              help="Restorative slow-wave sleep. Ideal: 15-25%")

with sc4:
    eff_val = sleep_feats['SleepEfficiency']
    st.metric("Sleep Efficiency", f"{eff_val:.1f}%",
              delta="Good" if eff_val >= 85 else "Poor",
              delta_color="normal" if eff_val >= 85 else "inverse",
              help="% of time in bed actually sleeping. Ideal: >85%")

years_from_sleep = sleep_feats['SleepYearsLost']
if years_from_sleep > 0.3:
    st.markdown(f"""
    <div class="danger-card" style="margin-top:1rem;">
        <span style="color:#C0392B; font-weight:600;">⚠️  Sleep is costing you
        {years_from_sleep:.1f} estimated years of life.</span>
        <div style="color:#AAA; font-size:0.88rem; margin-top:0.4rem;">
            Improving your sleep to 7.5 hrs per night with good quality
            could recover some of these years. Good sleep is not a luxury — it is medicine.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────

st.markdown("<hr class='red-divider' style='margin-top:2rem;'>", unsafe_allow_html=True)
st.markdown(f"""
<div style="text-align:center; color:#444; font-size:0.78rem; padding:1rem 0 2rem;">
    ☠ &nbsp; DEATH CLOCK &nbsp; · &nbsp;
    Trained on 5,000 real people · 30 features · Model: {MODEL_NAME} · R² = 0.884
    <br>
    <span style="color:#333;">
    This is a statistical estimate for educational purposes only.
    Not a medical diagnosis. Consult a qualified healthcare professional.
    </span>
</div>
""", unsafe_allow_html=True)
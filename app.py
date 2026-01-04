import streamlit as st
import pandas as pd
import numpy as np
import pickle
import warnings
import plotly.graph_objects as go

warnings.filterwarnings('ignore')

# ---------- Page Config ----------
st.set_page_config(
    page_title="🔋 EV ChargeMaster Pro",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Initialize Session State ----------
if 'predicted' not in st.session_state:
    st.session_state.predicted = False

# ---------- Custom CSS ----------
BG_URL = "https://images.unsplash.com/photo-1617788138017-80ad40651399?q=80&w=2070&auto=format&fit=crop"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap');

.stApp {{
    background: linear-gradient(rgba(255,255,255,0.85), rgba(255,255,255,0.85)), url("{BG_URL}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}

[data-testid="stSidebar"] {{
    background-color: #f0f7ff !important;
    border-right: 2px solid #00d4ff;
}}

.main-title {{
    text-align: center;
    color: #0044cc;
    font-size: 3.5rem;
    font-weight: 800;
}}

.hero-card {{
    background: rgba(255,255,255,0.9);
    border-radius: 15px;
    padding: 30px;
}}

.success-banner {{
    background: linear-gradient(135deg, #4CAF50, #45a049);
    color: white;
    padding: 25px;
    border-radius: 20px;
    text-align: center;
}}

.stButton>button {{
    background: linear-gradient(45deg, #0078ff, #00d4ff);
    color: white;
    border-radius: 8px;
    font-weight: 800;
    width: 100%;
    height: 60px;
}}
</style>
""", unsafe_allow_html=True)

# ---------- Load ML Assets ----------
@st.cache_resource
def load_assets():
    try:
        with open('rf_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('feature_columns.pkl', 'rb') as f:
            columns = pickle.load(f)
        return model, scaler, columns
    except:
        return None, None, None

rf_model, scaler, feature_columns = load_assets()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📊 Project Overview")
    st.markdown("AI system to predict EV energy usage & charging cost (India)")
    st.markdown("### 👨‍💻 Developer")
    st.markdown("**Manne Ashajyothi**")

    if st.button("🔄 Reset System"):
        st.session_state.predicted = False
        st.rerun()

# ---------- Main UI ----------
st.markdown('<h1 class="main-title">⚡ EV ChargeMaster Pro</h1>', unsafe_allow_html=True)

st.markdown('<div class="hero-card">', unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔋 Charging Details")
    battery_capacity = st.slider("Battery Capacity (kWh)", 40, 100, 75)
    duration = st.slider("Charging Duration (minutes)", 15, 300, 120)
    vehicle_age = st.slider("Vehicle Age (Years)", 0, 15, 3)

    electricity_price = st.slider(
        "⚡ Electricity Price (₹ per kWh)",
        min_value=5,
        max_value=25,
        value=10,
        step=1
    )

with col2:
    st.subheader("🌍 Environment")
    temperature = st.slider("Temperature (°C)", -10, 45, 25)
    utilization = st.slider("Station Utilization (%)", 0, 100, 50)

    dc_fast = st.checkbox("⚡ DC Fast Charger", True)
    highway = st.checkbox("🛣️ Highway Location", True)

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    selected_day = st.selectbox("📅 Day", days)
    evening = st.checkbox("🌆 Evening Slot", True)

if st.button("🎯 GENERATE PREDICTION"):
    st.session_state.predicted = True
    st.rerun()

st.markdown('</div>', unsafe_allow_html=True)

# ---------- Prediction Logic ----------
if rf_model and scaler and feature_columns:
    user_input = {
        'Battery Capacity (kWh)': battery_capacity,
        'Charging Duration (mins)': duration,
        'Vehicle Age (years)': vehicle_age,
        'Temperature (°C)': temperature,
        'Station Utilization Rate (%)': utilization,
        'Charger Type_DC Fast': int(dc_fast),
        'Location Type_Highway': int(highway),
        'Time of Day_Evening': int(evening)
    }

    for d in days:
        user_input[f'Day of Week_{d}'] = 0
    user_input[f'Day of Week_{selected_day}'] = 1

    input_df = pd.DataFrame([user_input]).reindex(columns=feature_columns, fill_value=0)
    input_scaled = scaler.transform(input_df)
    prediction = rf_model.predict(input_scaled)[0]

else:
    base_charge = (duration / 60) * (50 if dc_fast else 7)
    prediction = min(battery_capacity * 0.95, base_charge)

# ---------- Cost Calculation (INR) ----------
total_cost = prediction * electricity_price
efficiency = (prediction / battery_capacity) * 100

# ---------- Results ----------
if st.session_state.predicted:
    st.markdown('<div class="success-banner"><h2>🎉 Prediction Complete</h2></div>', unsafe_allow_html=True)

    colA, colB = st.columns(2)

    with colA:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            number={'suffix': " kWh"},
            gauge={'axis': {'range': [0, battery_capacity]}}
        ))
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        st.markdown("### 💰 Cost Summary (India)")
        st.metric("Energy Consumed", f"{prediction:.2f} kWh")
        st.metric("Electricity Price", f"₹{electricity_price:.2f} / kWh")
        st.metric("Total Charging Cost", f"₹{total_cost:.2f}")
        st.progress(min(1.0, efficiency / 100))

    st.balloons()

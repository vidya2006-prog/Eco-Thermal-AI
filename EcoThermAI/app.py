import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta
import os

# Page Config
st.set_page_config(page_title="EcoTherm AI | Boiler & Carbon Copilot", layout="wide", page_icon="🔥")

# --- 1. SIMULATED HISTORICAL & LIVE DATA + ML MODEL ---
@st.cache_resource
def train_emission_model():
    np.random.seed(42)
    n_samples = 1000
    # Simulated Boiler Sensor Features
    fuel_flow = np.random.uniform(500, 1200, n_samples)       # kg/hr
    air_fuel_ratio = np.random.uniform(10.0, 16.0, n_samples) # optimal ~12.5
    steam_temp = np.random.uniform(350, 520, n_samples)       # Celsius
    biomass_mix = np.random.uniform(0, 40, n_samples)         # % biomass

    # Physics-inspired CO2 emission & Efficiency formula
    co2_emissions = (
        0.85 * fuel_flow
        + 25 * np.abs(air_fuel_ratio - 12.5)
        - 4.5 * biomass_mix
        + np.random.normal(0, 15, n_samples)
    )
    efficiency = (
        92.0
        - 1.8 * np.abs(air_fuel_ratio - 12.5)
        - 0.01 * (steam_temp - 420) ** 2
        + np.random.normal(0, 0.5, n_samples)
    )

    df = pd.DataFrame({
        "fuel_flow": fuel_flow,
        "air_fuel_ratio": air_fuel_ratio,
        "steam_temp": steam_temp,
        "biomass_mix": biomass_mix,
        "co2_emissions": co2_emissions,
        "efficiency": np.clip(efficiency, 70, 96)
    })

    X = df[["fuel_flow", "air_fuel_ratio", "steam_temp", "biomass_mix"]]
    model_co2 = RandomForestRegressor(n_estimators=50, random_state=42).fit(X, df["co2_emissions"])
    model_eff = RandomForestRegressor(n_estimators=50, random_state=42).fit(X, df["efficiency"])
    return df, model_co2, model_eff

hist_df, model_co2, model_eff = train_emission_model()

# Session State for Live Simulation & Agentic Fix
if "anomaly_mode" not in st.session_state:
    st.session_state.anomaly_mode = False
if "agent_applied" not in st.session_state:
    st.session_state.agent_applied = False

# --- HEADER ---
st.title("🔥 EcoTherm AI — Agentic Boiler & Carbon Optimization Copilot")
st.caption("Thermax InnoMax Prototype | Real-Time Energy Optimization, Emission Forecasting & Autonomous ESG Reporting")

# --- SIDEBAR CONTROLS (DEMO SIMULATOR) ---
st.sidebar.header("🎛️ Plant Control & Demo Simulator")
if st.sidebar.button("⚠️ Simulate Emission Spike (Anomaly)", use_container_width=True):
    st.session_state.anomaly_mode = True
    st.session_state.agent_applied = False

if st.sidebar.button("🔄 Reset to Normal Operation", use_container_width=True):
    st.session_state.anomaly_mode = False
    st.session_state.agent_applied = False

api_key = st.sidebar.text_input("Gemini API Key (Optional for live LLM)", type="password")

# Current Sensor Readings based on Industry & Simulation State

industry_profiles = {
    "Pharma Manufacturing (Critical Steam Stability)": [950.0, 12.7, 422.0, 15.0],
    "FMCG & Food Processing (High Fuel Cost & ESG Pressure)": [1050.0, 13.2, 415.0, 10.0],
    "Agro-Biomass Boiler (Fuel Moisture & Slagging Issues)": [1000.0, 12.9, 405.0, 35.0]
}

industry_profiles = {
    "Pharma Manufacturing (Critical Steam Stability)": [950.0, 12.7, 422.0, 15.0],
    "FMCG & Food Processing (High Fuel Cost & ESG Pressure)": [1050.0, 13.2, 415.0, 10.0],
    "Agro-Biomass Boiler (Fuel Moisture & Slagging Issues)": [1000.0, 12.9, 405.0, 35.0]
}

industry_mode = st.sidebar.selectbox(
    "Select Plant Type",
    [
        "Pharma Manufacturing (Critical Steam Stability)",
        "FMCG & Food Processing (High Fuel Cost & ESG Pressure)",
        "Agro-Biomass Boiler (Fuel Moisture & Slagging Issues)"
    ]
)

curr_fuel, curr_afr, curr_temp, curr_biomass = industry_profiles[industry_mode]
if st.session_state.anomaly_mode and not st.session_state.agent_applied:
    curr_fuel += 130
    curr_afr = 15.2
    curr_temp += 43
    curr_biomass = 5.0

elif st.session_state.agent_applied:
    curr_fuel -= 10
    curr_afr = 12.6
    curr_temp = 425.0
    curr_biomass = 25.0
input_df = pd.DataFrame([[curr_fuel, curr_afr, curr_temp, curr_biomass]],
                        columns=["fuel_flow", "air_fuel_ratio", "steam_temp", "biomass_mix"])
pred_co2 = model_co2.predict(input_df)[0]
pred_eff = model_eff.predict(input_df)[0]
hourly_cost = round(curr_fuel * (1 - curr_biomass / 100) * 14 + curr_fuel * (curr_biomass / 100) * 9, 0)

# --- 2. KPI METRICS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Boiler Thermal Efficiency", f"{pred_eff:.1f}%",
            delta="-6.4% (Critical)" if st.session_state.anomaly_mode and not st.session_state.agent_applied else "+1.8% Optimal")
col2.metric("Live CO₂ Emission Rate", f"{pred_co2:.0f} kg/hr",
            delta="+195 kg/hr Spike" if st.session_state.anomaly_mode and not st.session_state.agent_applied else "-140 kg/hr Saved",
            delta_color="inverse")
col3.metric("Biomass Co-Firing Mix", f"{curr_biomass:.0f}%", delta="Clean Fuel Share")
col4.metric("Est. Fuel Cost / Hr", f"₹{hourly_cost:,.0f}")

st.divider()

# --- 3. AGENTIC AI COPILOT SECTION ---
left_col, right_col = st.columns([1.3, 1])

with left_col:
    st.subheader("📈 24-Hour Predictive Emission & Efficiency Forecast")
    hours = [datetime.now() + timedelta(hours=i) for i in range(24)]
    trend_factor = np.linspace(1.0, 1.18, 24) if (st.session_state.anomaly_mode and not st.session_state.agent_applied) else np.linspace(1.0, 0.94, 24)
    forecast_df = pd.DataFrame({
        "Time": hours,
        "Predicted CO2 (kg/hr)": pred_co2 * trend_factor + np.random.normal(0, 8, 24),
        "Regulatory Limit (kg/hr)": [850] * 24
    })
    fig = px.line(forecast_df, x="Time", y=["Predicted CO2 (kg/hr)", "Regulatory Limit (kg/hr)"],
                  color_discrete_map={"Predicted CO2 (kg/hr)": "#FF4B4B" if st.session_state.anomaly_mode and not st.session_state.agent_applied else "#00CC96",
                                      "Regulatory Limit (kg/hr)": "#FFA15A"})
    st.plotly_chart(fig, width="stretch")

with right_col:
    st.subheader("🤖 Agentic AI Autonomous Copilot")
    if st.session_state.anomaly_mode and not st.session_state.agent_applied:
        st.error("🚨 **Anomaly Detected:** Excess Air-to-Fuel Ratio (15.2) & High Flue Gas Heat Loss!")
        st.markdown("""
        **Agent Root-Cause Diagnosis:**
        1. Air damper drift increased excess oxygen, dropping thermal efficiency to **82.4%**.
        2. Projected CO₂ will breach the **850 kg/hr ESG threshold** within 45 minutes.

        **Recommended Autonomous Action Plan:**
        * Adjust Air-to-Fuel Ratio from `15.2` → `12.6`
        * Increase Biomass Co-firing Mix from `5%` → `25%`
        * **Estimated Impact:** Saves **₹2,740/hr** & cuts **185 kg CO₂/hr**
        """)
        if st.button("✅ Approve & Execute Agent Optimization", type="primary", use_container_width=True):
            st.session_state.agent_applied = True
            st.rerun()
    elif st.session_state.agent_applied:
        st.success("✅ **Autonomous Action Executed!** Boiler parameters stabilized. Efficiency restored and CO₂ emissions are back below regulatory limits.")
    else:
        st.info("🟢 **System Nominal:** Agentic Copilot is continuously monitoring 14 boiler telemetry parameters. Click **'Simulate Emission Spike'** in the sidebar to test autonomous intervention.")

st.divider()

# --- 4. AUTOMATED SUSTAINABILITY & ESG REPORT GENERATOR ---
st.subheader("📄 Automated ESG & Carbon Audit Report (GenAI)")
if st.button("Generate Shift Sustainability Report"):
    report_text = f"""
    ============================================================
    THERMAX ECOTHERM AI - AUTOMATED SHIFT SUSTAINABILITY REPORT
    Generated Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    ============================================================
    1. OPERATIONAL SUMMARY:
       - Average Thermal Efficiency : {pred_eff:.2f}%
       - Current CO2 Emission Rate  : {pred_co2:.2f} kg/hr
       - Biomass Fuel Substitution  : {curr_biomass:.0f}%
       - Hourly Operational Cost    : INR {hourly_cost:,.0f}

    2. COMPLIANCE & CARBON REDUCTION AUDIT:
       - Status: {'COMPLIANT (Within 850 kg/hr Limit)' if pred_co2 <= 850 else 'ACTION REQUIRED (Threshold Exceeded)'}
       - AI Intervention Savings: ~1.48 Tonnes CO2 saved per 8-hour shift.
       - Recommendation: Maintain Air-to-Fuel ratio between 12.4 - 12.8 for optimal combustion.
    ============================================================
    """
    st.code(report_text, language="text")
    st.download_button("⬇️ Download ESG Audit Report (.txt)", report_text, file_name="EcoTherm_ESG_Report.txt")
    st.sidebar.markdown("---")
st.sidebar.subheader("🏭 Real-World Industry Context")

# --- REAL-WORLD HUMAN & INDUSTRY IMPACT SECTION ---
st.markdown("---")
st.subheader("🌍 Why This Matters: Human Lives & Real-World Industrial Impact")

# Automatically check if anomaly mode is active based on your session state
is_spike = st.session_state.get("anomaly", False) or st.session_state.get("spike", False)

co2_saved_hr = 0 if is_spike else 140
pm25_avoided_g = round(co2_saved_hr * 0.85, 1)
trees_equiv = 0 if is_spike else 154
annual_savings_lakhs = 0.0 if is_spike else 146.5

h1, h2, h3 = st.columns(3)

with h1:
    if is_spike:
        st.error(
            "**🫁 Worker & Community Health Alert**\n\n"
            "High NOx & PM2.5 spike detected! Prolonged exposure risks acute respiratory "
            "stress for boiler-house operators and nearby residential neighborhoods."
        )
    else:
        st.info(
            f"**🫁 Cleaner Air for Workers & Locals**\n\n"
            f"Preventing **{pm25_avoided_g} g/hr** of toxic PM2.5 & NOx directly protects "
            f"shift workers' lungs and reduces asthma/smog in surrounding communities."
        )

with h2:
    if is_spike:
        st.error(
            "**🌡️ Carbon & ESG Penalty Risk**\n\n"
            "Uncontrolled emission surge violates daily carbon caps—wasting the equivalent "
            "of **150+ mature trees'** daily CO₂ absorption every few hours."
        )
    else:
        st.success(
            f"**🌱 Climate & Net-Zero Relief**\n\n"
            f"Saving **{co2_saved_hr} kg/hr CO₂** equals the daily carbon absorption of "
            f"**~{trees_equiv} mature trees**, keeping the plant compliant with India's PAT & ESG norms."
        )

with h3:
    if is_spike:
        st.error(
            "**⚠️ Critical Equipment & Safety Hazard**\n\n"
            "Flue gas overheating risks boiler tube rupture, steam-line failure, and "
            "ruined production batches worth **₹15+ Lakhs** if not corrected immediately."
        )
    else:
        st.warning(
            f"**🛡️ Zero-Accident Operator Safety**\n\n"
            f"24/7 AI monitoring eliminates manual gauge fatigue, prevents fatal pressure "
            f"surges, and saves **₹{annual_savings_lakhs} Lakhs/yr** in fuel & downtime."
        )
        # --- DETAILED INDUSTRIAL PROBLEM & ROOT-CAUSE ANALYSIS ---
st.markdown("---")
st.subheader("📋 Detailed Industrial Problem & Root-Cause Breakdown")

# Detailed profiles for each industry mode
detailed_scenarios = {
    "Pharma Manufacturing (Critical Steam Stability)": {
        "title": "Unstable Boiler Steam Pressure & Incomplete Combustion During Sterilization",
        "overview": (
            "Pharmaceutical plants rely on continuous, high-purity steam for autoclaves, reactors, "
            "and cleanroom sterilization. Sudden batch load changes cause manual boiler controls to lag, "
            "triggering fuel-rich combustion, black smoke, and dangerous pressure drops."
        ),
        "root_causes": [
            "**Air-to-Fuel Ratio Lag:** Manual air dampers react 15–20 minutes after steam demand spikes, leaving unburnt fuel in the furnace.",
            "**Heat-Transfer Tube Fouling:** Soot and mineral scale buildup insulates boiler tubes, forcing operators to burn 5–7% extra fuel to maintain temperature.",
            "**Reactive Monitoring:** Shift operators must watch 40+ analog/SCADA parameters manually, missing early warning signs of flue gas overheating."
        ],
        "human_impact": (
            "Boiler-house operators face intense heat stress, fatigue, and toxic carbon monoxide/NOx exposure. "
            "A single pressure failure can ruin sterile medicine batches worth ₹15–25 Lakhs and delay critical patient drug supplies."
        ),
        "ai_solution": (
            "EcoTherm AI predicts batch steam demand 10 minutes ahead, trims excess O₂ automatically, "
            "and alerts maintenance teams to tube fouling before efficiency drops."
        )
    },
    "FMCG & Food Processing (High Fuel Cost & ESG Pressure)": {
        "title": "Excess Flue Gas Heat Loss & Unmonitored Scope-1 Carbon Spikes",
        "overview": (
            "Food, beverage, and FMCG factories run boilers 24/7 for drying, cooking, and packaging. "
            "Without real-time AI combustion tuning, up to 18% of thermal energy escapes straight up the chimney "
            "as wasted hot exhaust gas."
        ),
        "root_causes": [
            "**High Excess Air (O₂ > 6%):** Too much cold air enters the furnace, cooling the flame and wasting fossil/biomass fuel.",
            "**Static Fuel Blending:** Operators run fixed fossil-to-biomass ratios instead of dynamically increasing clean biomass during peak hours.",
            "**Delayed ESG Audits:** Emissions are calculated manually once a month in spreadsheets, hiding daily compliance breaches."
        ],
        "human_impact": (
            "Higher fuel costs drive up everyday food and household product prices for consumers, while "
            "continuous particulate emissions worsen air quality and respiratory illness in densely populated industrial belts."
        ),
        "ai_solution": (
            "EcoTherm AI continuously balances furnace air-fuel ratios, maximizes safe biomass co-firing, "
            "and generates instant, audit-ready ESG carbon reports every shift."
        )
    },
    "Agro-Biomass Boiler (Fuel Moisture & Slagging Issues)": {
        "title": "Severe Emission Surges & Slagging from Variable Agricultural Biomass Fuel",
        "overview": (
            "Replacing coal with agricultural waste (rice husk, sawdust, briquettes) cuts carbon, "
            "but fluctuating moisture levels cause unstable furnace temperatures, heavy smoke, and ash clinker blockages."
        ),
        "root_causes": [
            "**High Feedstock Moisture (>25%):** Damp agricultural briquettes absorb furnace heat to evaporate water, causing incomplete combustion and CO₂/PM spikes.",
            "**Ash Slagging & Clinker Buildup:** Silica in agro-waste melts at high temperatures, clogging air grates and choking oxygen flow.",
            "**Manual Grate & Blower Guessing:** Operators lack real-time calorific feedback to adjust grate speed and secondary air blowers."
        ],
        "human_impact": (
            "Severe smoke back-drafts expose rural and semi-urban plant workers to hazardous PM2.5 particulates, "
            "while manual clinker removal puts workers near extreme heat hazards."
        ),
        "ai_solution": (
            "EcoTherm AI detects combustion temperature drops caused by wet fuel in real time, adjusts blower speeds "
            "automatically, and flags early slagging to keep workers safe."
        )
    }
}

# Fallback safety in case industry_mode has a slight string difference
selected_detail = detailed_scenarios.get(
    industry_mode,
    list(detailed_scenarios.values())[0]
)

# Render inside a clean bordered container on the dashboard
with st.container(border=True):
    st.markdown(f"### 🏭 {selected_detail['title']}")
    st.markdown(f"**What is Happening (Problem Statement):** {selected_detail['overview']}")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### ⚙️ Technical Root Causes")
        for cause in selected_detail["root_causes"]:
            st.markdown(f"- {cause}")

    with col_right:
        st.markdown("#### 🧑‍🏭 Real-World Human & Business Impact")
        st.warning(selected_detail["human_impact"])
        st.markdown("#### 🤖 How EcoTherm AI Solves It")
        st.success(selected_detail["ai_solution"])
        # --- HUMAN HEALTH & DISEASE PREVENTION IMPACT ---
st.markdown("---")
st.subheader("🏥 Human Health & Diseases Prevented by EcoTherm AI")
st.markdown(
    "Inefficient industrial combustion releases **PM2.5, NOx, SO₂, and Carbon Monoxide (CO)**—directly "
    "causing severe health conditions among boiler operators and nearby communities:"
)

d1, d2, d3, d4 = st.columns(4)

with d1:
    with st.container(border=True):
        st.markdown("#### 🫁 Respiratory Illnesses")
        st.markdown("**Pollutants:** PM2.5, NOx, SO₂")
        st.markdown(
            "- **Asthma & Bronchitis:** Acute airway inflammation and wheezing.\n"
            "- **COPD:** Permanent lung damage from long-term smoke inhalation.\n"
            "- **Lung Cancer:** WHO-classified carcinogenic risk from deep-lung soot."
        )

with d2:
    with st.container(border=True):
        st.markdown("#### ❤️ Cardiovascular Risks")
        st.markdown("**Pollutants:** Fine PM2.5 & CO")
        st.markdown(
            "- **Heart Attacks & Strokes:** Ultrafine particles enter the bloodstream, triggering clots and hypertension.\n"
            "- **Ischemic Heart Disease:** Chronic vascular stress in factory-belt residents."
        )

with d3:
    with st.container(border=True):
        st.markdown("#### 🧠 Toxic Gas & Neural Harm")
        st.markdown("**Pollutants:** Carbon Monoxide & VOCs")
        st.markdown(
            "- **CO Poisoning:** Incomplete combustion starves the brain and heart of oxygen.\n"
            "- **Childhood & Neural Impact:** Impaired lung growth and cognitive stress in nearby neighborhoods."
        )

with d4:
    with st.container(border=True):
        st.markdown("#### 🧑‍🏭 Occupational Hazards")
        st.markdown("**Cause:** Manual Boiler Operation")
        st.markdown(
            "- **Heat Stroke & Burns:** Prolonged exposure to high-temperature furnaces and ash slagging.\n"
            "- **Operator Fatigue:** High stress from manually tracking 40+ pressure and emission gauges."
        )

if is_spike:
    st.error(
        "⚠️ **ACTIVE HEALTH WARNING:** Current emission spike elevates local PM2.5 & CO levels—"
        "increasing acute asthma, headache, and respiratory distress risks for on-duty plant staff!"
    )
else:
    st.success(
        "✅ **ACTIVE HEALTH PROTECTION:** EcoTherm AI's real-time O₂ trim and combustion optimization "
        "keeps toxic PM2.5, NOx, and CO within safe WHO & CPCB limits."
    )
    # --- CYBERSECURITY & INDUSTRIAL DATA PROTECTION ---
st.markdown("---")
st.subheader("🔐 Industrial AI Cybersecurity & Data Protection")

cybersecurity_measures = [
    "Use Multi-Factor Authentication (MFA) for authorized users.",
    "Separate IT networks from industrial OT networks.",
    "Encrypt sensitive industrial data during transmission.",
    "Use role-based access control for operators and administrators.",
    "Regularly update software and scan files for malware.",
    "Maintain secure backups and monitor unusual login activity.",
    "Restrict remote access to authorized personnel only.",
    "Never allow AI recommendations to bypass boiler safety interlocks."
]

for measure in cybersecurity_measures:
    st.markdown(f"- ✅ {measure}")

st.warning(
    "Cybersecurity protection is essential for preventing unauthorized access, "
    "data theft and malware attacks. This dashboard does not perform actual security scans."
)


# --- GOVERNMENT LAWS & REGULATORY FRAMEWORK ---
st.markdown("---")
st.subheader("⚖️ Government Laws & Industrial Compliance in India")

laws = {
    "Boilers Act, 2025":
        "Framework concerning boiler safety, inspection and statutory requirements.",
    "Air (Prevention and Control of Pollution) Act, 1981":
        "Framework for prevention and control of air pollution.",
    "Environment (Protection) Act, 1986":
        "Provides a framework for environmental protection and standards.",
    "IT Act, 2000":
        "Addresses specified cyber offences and unauthorized computer-related activities.",
    "Digital Personal Data Protection Act, 2023":
        "Framework concerning the processing and protection of digital personal data.",
    "Occupational Safety, Health and Working Conditions Code, 2020":
        "Framework concerning workplace health, safety and working conditions."
}

for law, description in laws.items():
    with st.expander(law):
        st.write(description)

st.info(
    "Applicability depends on current commencement notifications, rules, "
    "plant category and state requirements. This section is for educational "
    "reference and does not certify legal compliance."
)


# --- WORKER SAFETY RECOMMENDATIONS ---
st.markdown("---")
st.subheader("🧑‍🏭 Worker Safety Recommendations")

worker_safety = {
    "Heat Stress": "Provide drinking water, ventilation, rest breaks and heat-risk monitoring.",
    "Toxic Gas Exposure": "Use suitable gas detectors, ventilation and emergency evacuation procedures.",
    "Dust and Particulate Matter": "Monitor workplace exposure and provide appropriate protective equipment.",
    "Steam Leakage": "Maintain pipelines, insulation, valves and safe isolation procedures.",
    "Operator Fatigue": "Provide proper shift schedules, training and sufficient rest.",
    "Emergency Preparedness": "Conduct emergency drills and maintain first-aid and evacuation arrangements."
}

for hazard, solution in worker_safety.items():
    with st.expander(f"⚠️ {hazard}"):
        st.write(solution)


# --- GOVERNMENT POLICY RECOMMENDATIONS ---
st.markdown("---")
st.subheader("🏛️ Recommendations to Government")

government_actions = [
    "Encourage independent safety testing of industrial AI systems.",
    "Strengthen industrial pollution monitoring and inspections.",
    "Improve worker training and occupational health protection.",
    "Promote cybersecurity audits for industrial control systems.",
    "Support small industries in adopting cleaner technologies.",
    "Establish clear accountability for AI-related industrial incidents.",
    "Encourage transparent environmental reporting."
]

for action in government_actions:
    st.markdown(f"- {action}")


# --- FUTURE ENHANCEMENTS ---
st.markdown("---")
st.subheader("🚀 Future Scope of EcoTherm AI")

future_scope = [
    "Integration with verified real-time sensor data.",
    "Advanced prediction of boiler maintenance requirements.",
    "Improved emission forecasting using validated industrial datasets.",
    "Worker safety alert integration.",
    "Secure industrial data monitoring.",
    "More accurate sustainability and ESG reporting.",
    "Human approval and independent safety checks for every operational decision."
]

for item in future_scope:
    st.markdown(f"- 🔹 {item}")


# --- PROJECT DISCLAIMER & FOOTER ---
st.markdown("---")
st.subheader("📌 Project Disclaimer")

st.info(
    "EcoTherm AI is an educational prototype. Its sensor values, ML predictions, "
    "emission estimates and financial savings are simulated. It is not connected "
    "to real boiler equipment and cannot guarantee worker safety, emission "
    "compliance or disease prevention. Real-world deployment requires qualified "
    "engineering validation, calibrated sensors and independent safety systems."
)

st.success("🔥 EcoTherm AI — Smarter Energy, Cleaner Industry, Safer Workplaces")

st.caption("End of EcoTherm AI Prototype")

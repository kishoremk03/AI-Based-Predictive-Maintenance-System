import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration
st.set_page_config(
    page_title="Industrial Equipment Monitoring", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean, corporate CSS
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #F8F9FA;
    }
    /* Headers */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        color: #1E293B;
    }
    /* Improve button aesthetics */
    .stButton>button {
        background-color: #0F172A;
        color: white;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        border: none;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        background-color: #334155;
        border: none;
        color: white;
    }
    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    try:
        model = joblib.load("models/best_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        le = joblib.load("models/label_encoder.pkl")
        return model, scaler, le
    except Exception as e:
        return None, None, None

model, scaler, le = load_models()

# Sidebar Navigation
st.sidebar.title("Equipment Diagnostics")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", [
    "System Overview", 
    "Real-Time Diagnostics", 
    "Batch Analytics"
])
st.sidebar.markdown("---")
st.sidebar.caption("System Version: 1.2.0")
st.sidebar.caption("Model Iteration: D-Tree Production")

def dashboard_page():
    st.title("System Overview")
    st.markdown("High-level telemetry and status reporting for industrial machinery.")
    
    if not model:
        st.error("System Error: Prediction models not initialized. Please ensure training pipeline has been executed.")
        return

    st.markdown("### Fleet Status")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Total Active Units", value="1,204", delta="12 added this week")
    with col2:
        st.metric(label="Critical Alerts", value="12", delta="2 resolved today", delta_color="inverse")
    with col3:
        st.metric(label="Overall Fleet Health", value="98.5%", delta="-0.2% from last month")

    st.markdown("---")
    st.markdown("### Architecture Abstract")
    st.info(
        "This diagnostic platform leverages supervised machine learning to predict mechanical failures. "
        "By analyzing continuous telemetry—such as thermal variants, rotational inertia, and torque—the system "
        "identifies high-risk anomaly patterns prior to catastrophic failure, enabling proactive maintenance scheduling."
    )
    
def prediction_page():
    st.title("Real-Time Diagnostics")
    st.markdown("Input manual telemetry data to generate an immediate health assessment.")
    
    if not model:
        st.error("System Error: Prediction models not initialized.")
        return

    with st.form("prediction_form"):
        st.markdown("#### Environmental & Mechanical Parameters")
        
        col1, col2 = st.columns(2)
        with col1:
            m_type = st.selectbox("Equipment Class", ['L', 'M', 'H'], help="L: Low, M: Medium, H: High tier machinery")
            air_temp = st.number_input("Ambient Temperature (K)", min_value=250.0, max_value=350.0, value=300.0)
            process_temp = st.number_input("Core Process Temperature (K)", min_value=250.0, max_value=350.0, value=310.0)
            
        with col2:
            rot_speed = st.number_input("Rotational Velocity (RPM)", min_value=1000, max_value=3000, value=1500)
            torque = st.number_input("Applied Torque (Nm)", min_value=10.0, max_value=100.0, value=40.0)
            tool_wear = st.number_input("Tool Depreciation (minutes)", min_value=0, max_value=300, value=100)
            
        st.markdown("<br>", unsafe_allow_html=True)
        submit = st.form_submit_button("Execute Diagnostic Analysis")
        
    if submit and model and scaler and le:
        # Preprocessing input
        m_type_enc = le.transform([m_type])[0]
        temp_diff = process_temp - air_temp
        power = rot_speed * torque
        
        input_data = np.array([[m_type_enc, air_temp, process_temp, rot_speed, torque, tool_wear, temp_diff, power]])
        input_scaled = scaler.transform(input_data)
        
        # Prediction
        prob = model.predict_proba(input_scaled)[0][1]
        
        st.markdown("---")
        st.markdown("### Diagnostic Output")
        
        col_res1, col_res2 = st.columns([1, 2])
        with col_res1:
            st.metric("Probability of Failure", f"{prob*100:.2f}%")
            
        with col_res2:
            if prob < 0.2:
                st.success("**Status: Nominal**\n\nAll parameters within acceptable operational thresholds. No immediate action required.")
            elif prob < 0.5:
                st.warning("**Status: Elevated Risk**\n\nParameters indicate potential wear. Recommend scheduling preventative inspection within 72 hours.")
            else:
                st.error("**Status: Critical Vulnerability**\n\nHigh probability of imminent mechanical failure. Recommend immediate shutdown and structural assessment.")

def analytics_page():
    st.title("Batch Analytics Processing")
    st.markdown("Upload historical or aggregated telemetry logs for batch inference.")
    
    if not model:
        st.error("System Error: Prediction models not initialized.")
        return

    uploaded_file = st.file_uploader("Upload Telemetry CSV", type="csv")
    
    if uploaded_file and model and scaler and le:
        df = pd.read_csv(uploaded_file)
        
        with st.expander("View Raw Data Ingestion"):
            st.dataframe(df.head(10), use_container_width=True)
        
        if st.button("Initialize Batch Inference"):
            with st.spinner("Processing telemetry pipeline..."):
                # Clean and process
                batch_df = df.copy()
                if 'UDI' in batch_df.columns:
                    batch_df = batch_df.drop(['UDI', 'Product ID'], axis=1, errors='ignore')
                
                batch_df['Temp_Diff'] = batch_df['Process temperature [K]'] - batch_df['Air temperature [K]']
                batch_df['Power'] = batch_df['Rotational speed [rpm]'] * batch_df['Torque [Nm]']
                batch_df['Type'] = le.transform(batch_df['Type'])
                
                features = batch_df.drop('Machine failure', axis=1, errors='ignore')
                features_scaled = scaler.transform(features)
                
                predictions = model.predict(features_scaled)
                probs = model.predict_proba(features_scaled)[:, 1]
                
                df['Predicted_Failure'] = predictions
                df['Failure_Probability'] = np.round(probs, 4)
                
                st.success("Batch inference completed successfully.")
                
                st.markdown("### Aggregated Results")
                col1, col2 = st.columns([1, 2])
                with col1:
                    total = len(df)
                    failures = sum(predictions)
                    st.metric("Total Records Processed", total)
                    st.metric("Detected Anomalies (Failures)", failures)
                
                with col2:
                    fig, ax = plt.subplots(figsize=(7, 4))
                    sns.countplot(x='Predicted_Failure', data=df, palette=['#10B981', '#EF4444'])
                    plt.title("Distribution of Inference Results")
                    plt.xlabel("Predicted State (0: Nominal, 1: Failure)")
                    plt.ylabel("Count")
                    sns.despine()
                    st.pyplot(fig)
                    
                st.markdown("### Export Data")
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Annotated Telemetry (CSV)",
                    data=csv,
                    file_name="inference_results.csv",
                    mime="text/csv"
                )

if page == "System Overview":
    dashboard_page()
elif page == "Real-Time Diagnostics":
    prediction_page()
else:
    analytics_page()

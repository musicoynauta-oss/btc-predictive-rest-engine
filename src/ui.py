"""
Fintech & Crypto Predictor - Interactive Frontend
Built with Streamlit to consume live features and interact with the FastAPI gateway.
"""

import streamlit as st
import pandas as pd
import requests
import joblib
import numpy as np
import os

# 1. Page Configuration for Senior Branding
st.set_page_config(
    page_title="Fintech & Crypto Predictor",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Fintech & Crypto Predictor")
st.subheader("Enterprise-Grade Machine Learning Inference for Bitcoin Direction")

# FastAPI endpoint configuration
API_URL = "http://127.0.0"
PROCESSED_DATA_PATH = "data/processed/btc_usd_features.csv"

# 🛡️ CLOUD INFERENCE GUARDRAIL: Load models directly into memory if local API is unreachable
try:
    if os.path.exists("models/model.pkl") and os.path.exists("models/scaler.pkl"):
        cloud_model = joblib.load("models/model.pkl")
        cloud_scaler = joblib.load("models/scaler.pkl")
        local_model_loaded = True
    else:
        local_model_loaded = False
except Exception:
    local_model_loaded = False

# 2. Sidebar Control - Mode Selection
st.sidebar.header("🕹️ Control Panel")
app_mode = st.sidebar.selectbox("Choose Mode", ["Live Dashboard", "Market Simulator"])

if app_mode == "Live Dashboard":
    st.header("📊 Live Asset Dashboard")
    st.write("Displaying the latest calculated market metrics from the production database.")
    
    if not os.path.exists(PROCESSED_DATA_PATH):
        st.error(f"[!] Local processed features not found at: {PROCESSED_DATA_PATH}. Please run your pipeline scripts first.")
    else:
        df = pd.read_csv(PROCESSED_DATA_PATH)
        latest_row = df.iloc[-1]
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Date (Latest Candle)", str(latest_row['date']))
        col2.metric("Log Returns", f"{latest_row['log_returns']:.4f}")
        col3.metric("RSI (14 Per)", f"{latest_row['rsi']:.2f}")
        col4.metric("MACD Line", f"{latest_row['macd']:.4f}")
        
        payload = {
            "log_returns": float(latest_row['log_returns']),
            "rsi": float(latest_row['rsi']),
            "macd": float(latest_row['macd']),
            "macd_signal": float(latest_row['macd_signal'])
        }
        
        st.write("---")
        st.subheader("🔮 Live AI Market Forecast (One-Step-Ahead)")
        
        if st.button("Trigger Inference Engine"):
            # Hybrid routing logic
            raw_features = [payload["log_returns"], payload["rsi"], payload["macd"], payload["macd_signal"]]
            features_matrix = np.array(raw_features).reshape(1, -1)
            
            try:
                # Primary choice: Try communicating with the REST API
                response = requests.post(API_URL, json=payload, timeout=2)
                if response.status_code == 200:
                    result = response.json()
                    signal = result["market_signal"]
                    val = result["prediction_value"]
                    if "BULLISH" in signal: st.success(f"### {signal}")
                    else: st.error(f"### {signal}")
                    st.info(f"Model raw output (Expected Log Return): **{val:.6f}** (REST API Context)")
                else:
                    raise requests.exceptions.ConnectionError()
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                # Senior Fallback: Run standalone local inference if the API server is down
                if local_model_loaded:
                    features_scaled = cloud_scaler.transform(features_matrix)
                    prediction_decimal = float(cloud_model.predict(features_scaled)[0])
                    signal = "BULLISH 🟢 (Buy / Long Advantage)" if prediction_decimal > 0 else "BEARISH 🔴 (Sell / Short Advantage)"
                    if prediction_decimal > 0: st.success(f"### {signal}")
                    else: st.error(f"### {signal}")
                    st.info(f"Model raw output (Expected Log Return): **{prediction_decimal:.6f}** (Cloud Engine Dynamic Context)")
                else:
                    st.error("❌ Standalone artifacts missing. Deployment critical error.")

else:
    st.header("🎛️ Market Scenario Simulator")
    st.write("Manually alter technical indicator inputs to test the model's predictive limits.")
    
    st.markdown("### Adjust Technical Parameters:")
    sim_log_returns = st.slider("Simulated Log Returns", min_value=-0.10, max_value=0.10, value=0.00, step=0.001)
    sim_rsi = st.slider("Simulated RSI (14)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
    sim_macd = st.slider("Simulated MACD Line", min_value=-500.0, max_value=500.0, value=0.0, step=1.0)
    sim_macd_signal = st.slider("Simulated MACD Signal", min_value=-500.0, max_value=500.0, value=0.0, step=1.0)
    
    sim_macd_hist = sim_macd - sim_macd_signal
    st.info(f"Calculated MACD Histogram Reference: **{sim_macd_hist:.2f}**")
    
    manual_payload = {
        "log_returns": sim_log_returns,
        "rsi": sim_rsi,
        "macd": sim_macd,
        "macd_signal": sim_macd_signal
    }
    
    if st.button("Evaluate Scenario"):
        features_matrix = np.array([sim_log_returns, sim_rsi, sim_macd, sim_macd_signal]).reshape(1, -1)
        try:
            response = requests.post(API_URL, json=manual_payload, timeout=2)
            if response.status_code == 200:
                result = response.json()
                signal = result["market_signal"]
                val = result["prediction_value"]
                if "BULLISH" in signal: st.success(f"### {signal}")
                else: st.error(f"### {signal}")
                st.info(f"Model raw output (Expected Log Return): **{val:.6f}** (REST API Context)")
            else:
                raise requests.exceptions.ConnectionError()
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if local_model_loaded:
                features_scaled = cloud_scaler.transform(features_matrix)
                prediction_decimal = float(cloud_model.predict(features_scaled)[0])
                signal = "BULLISH 🟢 (Buy / Long Advantage)" if prediction_decimal > 0 else "BEARISH 🔴 (Sell / Short Advantage)"
                if prediction_decimal > 0: st.success(f"### {signal}")
                else: st.error(f"### {signal}")
                st.info(f"Model raw output (Expected Log Return): **{prediction_decimal:.6f}** (Cloud Engine Dynamic Context)")
            else:
                st.error("❌ Standalone artifacts missing. Deployment critical error.")

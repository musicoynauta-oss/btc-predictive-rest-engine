"""
Fintech & Crypto Predictor - Interactive Frontend
Built with Streamlit to consume live features and interact with the FastAPI gateway.
"""

import streamlit as st
import pandas as pd
import requests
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
API_URL = "http://127.0.0.1:8000/predict"
PROCESSED_DATA_PATH = "data/processed/btc_usd_features.csv"

# 2. Sidebar Control - Mode Selection
st.sidebar.header("🕹️ Control Panel")
app_mode = st.sidebar.selectbox("Choose Mode", ["Live Dashboard", "Market Simulator"])

if app_mode == "Live Dashboard":
    st.header("📊 Live Asset Dashboard")
    st.write("Displaying the latest calculated market metrics from the production database.")
    
    # QA Guardrail: Verify features database exists
    if not os.path.exists(PROCESSED_DATA_PATH):
        st.error(f"[!] Local processed features not found at: {PROCESSED_DATA_PATH}. Please run your pipeline scripts first.")
    else:
        # Load the latest row available (yesterday's closed candle features)
        df = pd.read_csv(PROCESSED_DATA_PATH)
        latest_row = df.iloc[-1]
        
        # Display key metrics in neat visual cards
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Date (Latest Candle)", str(latest_row['date']))
        col2.metric("Log Returns", f"{latest_row['log_returns']:.4f}")
        col3.metric("RSI (14 Per)", f"{latest_row['rsi']:.2f}")
        col4.metric("MACD Hist", f"{latest_row['macd_hist']:.4f}")
        
        # Prepare the payload automatically using data from the local database
        payload = {
            "log_returns": float(latest_row['log_returns']),
            "rsi": float(latest_row['rsi']),
            "macd_line": float(latest_row['macd_line']),
            "macd_signal": float(latest_row['macd_signal']),
            "macd_hist": float(latest_row['macd_hist'])
        }
        
        st.write("---")
        st.subheader("🔮 Live AI Market Forecast (One-Step-Ahead)")
        
        if st.button("Trigger Inherence Engine"):
            try:
                # Issue the HTTP POST request to our FastAPI engine running in background
                response = requests.post(API_URL, json=payload)
                
                if response.status_code == 200:
                    result = response.json()
                    signal = result["market_signal"]
                    val = result["prediction_value"]
                    
                    # Stylize the output based on signal results
                    if "BULLISH" in signal:
                        st.success(f"### {signal}")
                    else:
                        st.error(f"### {signal}")
                        
                    st.info(f"Model raw output (Expected Log Return): **{val:.6f}**")
                else:
                    st.error(f"API Error. Status Code: {response.status_code} | Details: {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Connection Refused: Ensure your FastAPI server is active (`uvicorn src.app:app`) on port 8000.")

else:
    st.header("🎛️ Market Scenario Simulator")
    st.write("Manually alter technical indicator inputs to test the model's predictive limits.")
    
    # 3. Interactive Inputs using Sliders
    st.markdown("### Adjust Technical Parameters:")
    sim_log_returns = st.slider("Simulated Log Returns", min_value=-0.10, max_value=0.10, value=0.00, step=0.001)
    sim_rsi = st.slider("Simulated RSI (14)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
    sim_macd_line = st.slider("Simulated MACD Line", min_value=-500.0, max_value=500.0, value=0.0, step=1.0)
    sim_macd_signal = st.slider("Simulated MACD Signal", min_value=-500.0, max_value=500.0, value=0.0, step=1.0)
    
    # The histogram is mathematically the difference between line and signal
    sim_macd_hist = sim_macd_line - sim_macd_signal
    st.info(f"Calculated MACD Histogram: **{sim_macd_hist:.2f}**")
    
    # Prepare Manual Payload
    manual_payload = {
        "log_returns": sim_log_returns,
        "rsi": sim_rsi,
        "macd_line": sim_macd_line,
        "macd_signal": sim_macd_signal,
        "macd_hist": sim_macd_hist
    }
    
    if st.button("Evaluate Scenario"):
        try:
            response = requests.post(API_URL, json=manual_payload)
            if response.status_code == 200:
                result = response.json()
                signal = result["market_signal"]
                val = result["prediction_value"]
                
                if "BULLISH" in signal:
                    st.success(f"### {signal}")
                else:
                    st.error(f"### {signal}")
                st.info(f"Model raw output (Expected Log Return): **{val:.6f}**")
            else:
                st.error(f"API Error: {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("❌ Connection Refused: Ensure your FastAPI server is active (`uvicorn src.app:app`).")

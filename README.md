---
title: Btc Predictive Rest Engine
emoji: 📈
colorFrom: green
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Enterprise ML pipeline for BTC directional trend.
---

# 📈 Institutional Fintech & Crypto Predictor v1.0
An enterprise-grade, end-to-end quantitative trading and machine learning pipeline designed to predict next-period Bitcoin (BTC-USD) directional movements. This production-ready system enforces strict financial guardrails, eliminates look-ahead bias, and validates statistical stationarity before feeding features into a regularized ML engine [README.md].

---

## 🏗️ 1. System Architecture Topology
The entire data and inference lifecycle is highly decoupled and modularized to comply with institutional software engineering principles:

```img
[ yfinance API ]
       │
       ▼ (Raw Data Ingestion)
[ src/ingestion.py ] ──> Writes ──> [ data/raw/btc_usd_raw.csv ]
                                                │
                                                ▼ (Vectorized Calculations)
                                     [ src/features.py ]
                                                │
                                                ├─> Log Returns (Symmetry)
                                                ├─> RSI (Wilder's Smoothing)
                                                └─> MACD (Momentum Decoupling)
                                                │
                                                ▼ (Output Generated)
                                     [ data/processed/btc_usd_features.csv ]
                                                │
       ┌────────────────────────────────────────┴────────────────────────────────────────┐
       ▼ (Rigorous Backtesting)                                                          ▼ (Production Deployment)
[ src/statistics.py ]                                                             [ src/train.py ]
       │                                                                                 │
       ├─> Augmented Dickey-Fuller (ADF)                                                 ├─> TimeSeriesSplit (5 Folds)
       └─> p-value <= 0.05 Verification (Stationarity)                                   ├─> Features Scaling
                                                                                         └─> Ridge Regularization (Alpha=60.1)
                                                                                                 │
                                                                                                 ▼ (Serializes Artifacts)
                                                                                      [ models/model.pkl & scaler.pkl ]
                                                                                                 │
                                                        ┌────────────────────────────────────────┴────────────────────────────────────────┐
                                                        ▼ (High-Throughput Microservice)                                                  ▼ (Analytical Client Interface)
                                                 [ src/app.py ] (FastAPI REST Engine)                                              [ src/ui.py ] (Streamlit Visualizer)
```

---

## 🧮 2. Econometric Justification & Statistical Guardrails

### The Danger of Non-Stationarity
Raw financial price series (such as asset spot prices) inherently exhibit **non-stationarity**, meaning their mean, variance, and autocorrelation structures drift over time. Attempting to train machine learning or linear regression algorithms directly on raw price data leads to **spurious regressions**, massive overfitting, and catastrophic failures in live environments.

### The Stationarity Solution
To overcome this limitation, this pipeline transforms prices into **Logarithmic Returns**:
\[R_t = \ln(P_t / P_{t-1}) = \ln(P_t) - \ln(P_{t-1})\]

Log returns provide temporal additivity and stabilize variance. Every feature space is rigorously audited in `src/statistics.py` using the **Augmented Dickey-Fuller (ADF) Test** with an automatic AIC lag selection criterion. 
* **Mathematical Guardrail:** The model blocks training unless the null hypothesis (H₀: the series contains a unit root and is non-stationary) is rejected with a strict confidence threshold of **p-value ≤ 0.05**.

### Look-Ahead Bias Prevention
To prevent information leakage from the future, target vectors are mapped utilizing vector shifts:
```python
df['target'] = df['log_returns'].shift(-1)
```
The final observation is structurally dropped during optimization (`df.dropna()`), and validation partitions are divided exclusively via `TimeSeriesSplit(n_splits=5)`, ensuring that the training set only uses historical vectors relative to the evaluation windows.

---

## 🛠️ 3. Production Run Guide

The system is fully containerized to guarantee identical execution environments across local workstations, staging servers, and high-performance cloud infrastructure (Hugging Face Spaces).

### Step 1: Clone the Repository
```bash
git clone https://github.com
cd btc-predictive-rest-engine
```

### Step 2: Build and Orchestrate via Docker
To abstract the virtual environments, install system packages, compile dependencies, and initialize the microservices, execute the following commands in your terminal:

```bash
# Build the production docker image
docker build -t crypto-predictor .

# Run the container exposing the multi-port entrypoint (Streamlit Native)
docker run -p 7860:7860 crypto-predictor
```

### Step 3: Access the Application Suite
Once the container initialization routine finishes:
* **Interactive UI (Streamlit):** Open your browser and navigate to `http://localhost:7860` to review financial indicators (RSI/MACD) and real-time `BULLISH`/`BEARISH` indicators [README.md] [Dockerfile].
* **REST API Endpoint (FastAPI):** Query the backend server directly or review the automated swagger documentation at `http://localhost:8000/docs` in local mode.

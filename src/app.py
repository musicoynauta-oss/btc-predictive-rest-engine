"""
Fintech & Crypto Predictor - Production API Gateway
Exposes a high-performance inference endpoint using FastAPI.
Loads pre-trained model and scaler weights to serve real-time predictions.
"""

import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# 1. Initialize FastAPI Application with OpenAPI Specifications
app = FastAPI(
    title="Fintech & Crypto Predictor API",
    description="Enterprise-grade inference endpoint for Bitcoin market direction forecasting.",
    version="1.0.0"
)

# 2. Production Guardrail: Load serialization artifacts globally in memory
MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    raise RuntimeError(
        f"[!] Critical Production Error: Serialization artifacts (.pkl) are missing in 'models/'. "
        f"Please execute 'python src/train.py' to generate artifacts before booting the server."
    )

# De-serialize objects into RAM once during bootstrap to guarantee microsecond inference
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# 3. Data Schema Definition via Pydantic for automated data quality control
class MarketFeaturesInput(BaseModel):
    log_returns: float = Field(..., description="Current period calculated log return", example=0.0125)
    rsi: float = Field(..., description="14-period RSI indicator with Wilder's smoothing", example=55.4)
    macd_line: float = Field(..., description="MACD Fast Line (EMA12 - EMA26)", example=150.3)
    macd_signal: float = Field(..., description="MACD Slow Signal Line (EMA9)", example=135.2)
    macd_hist: float = Field(..., description="MACD Histogram Momentum Difference", example=15.1)

# 4. System Health Monitor Endpoint (Diagnostics)
@app.get("/", tags=["Health"])
def health_check():
    """Returns runtime system dependencies state."""
    return {
        "status": "healthy",
        "model_loaded": True,
        "scaler_loaded": True
    }

# 5. Core Market Inference Engine Endpoint
@app.post("/predict", tags=["Inference"])
def predict_market_direction(payload: MarketFeaturesInput):
    """
    Consumes live market metrics, scales inputs against historical parameters,
    and returns a deterministic asset direction forecast (Bullish/Bearish).
    """
    try:
        # Extract validated numerical payload arrays
        raw_features = [
            payload.log_returns,
            payload.rsi,
            payload.macd_line,
            payload.macd_signal,
            payload.macd_hist
        ]
        
        # Structure features list into a 2D matrix shape required by Scikit-Learn (1 row, 5 columns)
        features_matrix = np.array(raw_features).reshape(1, -1)
        
        # 🛡️ SENIOR USAGE OF THE SCALER: Apply .transform() only.
        # This uses the locked mean and standard deviation from training to block data drift.
        features_scaled = scaler.transform(features_matrix)
        
        # Execute rapid quantitative model inference in memory
        prediction_decimal = float(model.predict(features_scaled)[0])
        
        # Translate raw mathematical outputs into clear trading business intelligence
        market_signal = (
            "BULLISH 🟢 (Buy / Long Advantage)" 
            if prediction_decimal > 0 
            else "BEARISH 🔴 (Sell / Short Advantage)"
        )
        
        return {
            "prediction_value": prediction_decimal,
            "market_signal": market_signal,
            "status": "success"
        }
        
    except Exception as error:
        # Graceful exception routing to prevent runtime crash leakages
        raise HTTPException(
            status_code=500, 
            detail=f"Inference pipeline execution failure: {str(error)}"
        )

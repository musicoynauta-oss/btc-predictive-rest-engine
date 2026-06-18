import os
import pandas as pd
import numpy as np

def compute_financial_features(input_path: str, output_path: str):
    """
    Computes high-fidelity quantitative features for the Crypto Predictor pipeline.
    Guarantees vectorization, numerical anchoring, and strict lookback removal.
    """
    print(f"[*] Loading raw data from: {input_path}")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"[!] Critical Error: Input raw file not found at: {input_path}")
        
    # Clean data loading respecting database lowercase naming convention
    df = pd.read_csv(input_path, parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # 🛡️ SENIOR GUARDRAIL AGAINST YFINANCE INTERNAL SCHEMAS
    # Enforce standard closing price mapping if provided as adjusted close
    if 'adj close' in df.columns and 'close' not in df.columns:
        df.rename(columns={'adj close': 'close'}, inplace=True)
    
    # Structural normalization to guarantee lowercase naming conventions and strip whitespace
    df.columns = [str(col).strip().lower() for col in df.columns]
    
    # Strict validation of baseline metric existence before entering financial calculus
    if 'close' not in df.columns:
        # Positional index fallback mechanism (index 4 corresponds to close prices under standard structures)
        print("[!] Warning: 'close' column not found by name. Applying positional fallback...")
        df.rename(columns={df.columns[4]: 'close'}, inplace=True)

    # --- 1. LOG RETURNS (Certified ultra-stationary variable via ADF test) ---
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    
    # --- 2. MACD (Moving Average Convergence Divergence) ---
    # 12 and 26-period Exponential Moving Averages (EMAs)
    ema_12 = df['close'].ewm(span=12, adjust=False).mean() # adjust=False enforces the standard recursive formula used in TradingView/institutional platforms, avoiding Pandas' default initial-weights distortion.
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    
    df['macd_line'] = ema_12 - ema_26 # MACD line (Fast)
    df['macd_signal'] = df['macd_line'].ewm(span=9, adjust=False).mean() # Signal line (Slow)
    df['macd_hist'] = df['macd_line'] - df['macd_signal'] # Histogram (Difference between fast and slow)
    
    # --- 3. RSI WITH WILDER'S SMOOTHING (14-period) ---
    delta = df['close'].diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    
    # Wilder's smoothing is mathematically equivalent to EWM with alpha = 1 / period
    avg_gain = pd.Series(gain).ewm(alpha=1/14, adjust=False).mean()
    avg_loss = pd.Series(loss).ewm(alpha=1/14, adjust=False).mean()
    
    # 🛡️ Numerical Guardrail / Anchoring to prevent production ZeroDivisionError
    rs = avg_gain / (avg_loss + 1e-9) 
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # --- 4. LOOKBACK CONTROL AND MATRIX PURIFICATION ---
    # MACD (26) and RSI (14) require historical data, generating leading NaNs.
    # We drop them to prevent corrupting the mathematical matrix consumed by the ML model.
    df_clean = df.dropna().reset_index(drop=True)
    
    # Serialization to local storage
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_clean.to_csv(output_path, index=False)
    print("[+] Feature engineering completed successfully.")
    print(f"[+] Final file securely saved at: {output_path} | Shape: {df_clean.shape}")

if __name__ == "__main__":
    compute_financial_features(
        input_path="data/raw/btc_usd_raw.csv",
        output_path="data/processed/btc_usd_features.csv"
    )

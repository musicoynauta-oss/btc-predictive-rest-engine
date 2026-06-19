"""
Data Ingestion Module - Fintech & Crypto Predictor
Downloads historical financial data with enterprise-grade quality guardrails.
"""

import os
import sys
from datetime import datetime
import pandas as pd
import yfinance as yf

def fetch_crypto_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetches historical financial data from external API and applies quality constraints.
    """
    print(f"[*] Downloading data for {ticker} from {start_date} to {end_date}...")
    
    # 🛡️ THE ULTIMATE SENIOR SOLUTION: Explicitly disable multi-level index layout inside the download invocation
    raw_data = yf.download(
        ticker, 
        start=start_date, 
        end=end_date, 
        multi_level_index=False
    )
    
    if raw_data.empty:
        raise ValueError(f"[!] Error: No data fetched for ticker {ticker}.")
    
    df = raw_data.copy()  
    
    # Basic structural text normalization
    df.columns = [str(col).strip().lower() for col in df.columns]

    # Map 'adj close' if necessary
    if 'adj close' in df.columns and 'close' not in df.columns:
        df.rename(columns={'adj close': 'close'}, inplace=True)

    # Stabilize date index into an explicit database-ready column
    df.index.name = "date"
    df.reset_index(inplace=True)
    
    # QA Guardrails: Strict schema verification and column filtering
    required_columns = ["date", "open", "high", "low", "close", "volume"]
    df = df[[col for col in required_columns if col in df.columns]]
    
    # Type Enforcement: Guarantee deterministic data types
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
        
    print(f"[+] Ingestion successful. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    TICKER = "BTC-USD"
    START = "2020-01-01"
    END = datetime.now().strftime("%Y-%m-%d")
    
    try:
        btc_df = fetch_crypto_data(TICKER, START, END)
        output_path = "data/raw/btc_usd_raw.csv"
        btc_df.to_csv(output_path, index=False)
        print(f"[+] File securely saved at: {output_path}")
    except Exception as error:
        print(f"[-] Unexpected pipeline error inside ingestion: {error}", file=sys.stderr)
        sys.exit(1)

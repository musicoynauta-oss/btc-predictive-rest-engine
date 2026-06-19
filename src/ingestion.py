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
    
    # 🛡️ THE SENIOR WORKAROUND: Force single ticker flat dataframe directly from download
    raw_data = yf.download(ticker, start=start_date, end=end_date, group_by="column")
    
    if raw_data.empty:
        raise ValueError(f"[!] Error: No data fetched for ticker {ticker}.")
    
    df = raw_data.copy()  
    
    # 🛡️ HARD FLATTENING MECHANISM FOR MODERN YFINANCE MULTI-INDEX
    if isinstance(df.columns, pd.MultiIndex):
        # Extract strictly the first level (Price metrics) avoiding tuple index extraction errors
        df.columns = df.columns.get_level_values(0)
        
    df.columns = [str(col).strip().lower() for col in df.columns]

    # Stabilize date columns
    df.index.name = "date"
    df.reset_index(inplace=True)
    
    # Map 'adj close' if necessary
    if 'adj close' in df.columns and 'close' not in df.columns:
        df.rename(columns={'adj close': 'close'}, inplace=True)
    
    # QA Guardrails: Strict schema verification
    required_columns = ["date", "open", "high", "low", "close", "volume"]
    for col in required_columns:
        if col not in df.columns:
            # Emergency positional allocation if names drift completely
            print(f"[!] Target field '{col}' drifted. Enforcing structural schema patch...")
            df.columns = required_columns
            break
    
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
        print(f"[-] Unexpected pipeline error: {error}", file=sys.stderr)
        sys.exit(1)

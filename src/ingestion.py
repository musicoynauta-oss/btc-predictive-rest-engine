"""
Data Ingestion Module - Fintech & Crypto Predictor
Downloads historical financial data with enterprise-grade quality guardrails.
"""

import os
from datetime import datetime
import pandas as pd
import yfinance as yf

def fetch_crypto_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetches historical financial data from external API and applies quality constraints.
    """
    print(f"[*] Downloading data for {ticker} from {start_date} to {end_date}...")
    
    # Raw ingestion from external API
    raw_data = yf.download(ticker, start=start_date, end=end_date)
    
    # 1. QA Guardrail: Validate API response is not empty
    assert not raw_data.empty, f"[!] Error: No data fetched for ticker {ticker}."
    
    # 2. Enterprise In-Memory Control: Deep clone to prevent side-effects
    df = raw_data.copy()  
    
    # 3. API MultiIndex Fix: Extract ONLY the first element of the tuple if it is a MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    else:
        df.columns = [col for col in df.columns]

    # 4. Structural Normalization: Database-ready lowercase naming convention
    df.columns = [str(col).strip().lower() for col in df.columns]
    df.index.name = "date"
    df.reset_index(inplace=True)
    
    # 5. QA Guardrails: Strict schema verification
    required_columns = ["date", "open", "high", "low", "close", "volume"]
    for col in required_columns:
        assert col in df.columns, f"[!] Schema Error: Missing required column '{col}'. Columns found: {list(df.columns)}"
    
    # 6. Type Enforcement: Guarantee deterministic data types
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
        
    print(f"[+] Ingestion successful. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    # Ensure local isolated directory exists
    os.makedirs("data/raw", exist_ok=True)
    
    TICKER = "BTC-USD"
    START = "2020-01-01"
    END = datetime.now().strftime("%Y-%m-%d")
    
    try:
        btc_df = fetch_crypto_data(TICKER, START, END)
        
        # Clean serialization to local storage
        output_path = "data/raw/btc_usd_raw.csv"
        btc_df.to_csv(output_path, index=False)
        print(f"[+] File securely saved at: {output_path}")
        
    except AssertionError as error:
        print(f"[-] QA Guardrail triggered: {error}")
    except Exception as error:
        print(f"[-] Unexpected pipeline error: {error}")

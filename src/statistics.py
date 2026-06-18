import os
import sys
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Loads raw data from disk and performs basic structure validation.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Target raw file not found at: {filepath}")
    
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)

def execute_adf_test(series: pd.Series, variable_name: str) -> None:
    """
    Runs the Augmented Dickey-Fuller test to diagnose stationarity.
    Uses Akaike Information Criterion (AIC) for automatic lag selection.
    """
    print(f"\n" + "="*60)
    print(f"Augmented Dickey-Fuller (ADF) Test: {variable_name}")
    print("="*60)
    
    # Dropna handles the shift boundaries without breaking the matrix
    cleaned_series = series.dropna()
    
    # Execution of the statistical test
    adf_stat, p_value, used_lag, nobs, critical_values, icbest = adfuller(
        cleaned_series, 
        autolag="AIC"
    )
    
    print(f"ADF Statistic      : {adf_stat:.6f}")
    print(f"p-value            : {p_value:.6e}")
    print(f"Lags Used          : {used_lag}")
    print(f"Observations (N)   : {nobs}")
    print("Critical Values    :")
    for key, value in critical_values.items():
        print(f"   {key:5s}: {value:.6f}")
    
    # Statistical Decision (Alpha = 0.05)
    if p_value <= 0.05:
        print("\nConclusion: STATIONARY")
        print("Diagnosis : Reject H0. The series does not have a unit root.")
    else:
        print("\nConclusion: NON-STATIONARY")
        print("Diagnosis : Fail to reject H0. The series possesses a unit root.")
    print("="*60)

def main() -> None:
    input_path = "data/raw/btc_usd_raw.csv"
    
    try:
        df = load_raw_data(input_path)
        
        # Test 1: Original Close Price (Using lowercase 'close' from your ingestion module)
        execute_adf_test(df["close"], "Raw Close Price (USD)")
        
        # Test 2: Mathematical Log Returns (First difference of natural log)
        log_returns = np.log(df["close"] / df["close"].shift(1))
        execute_adf_test(log_returns, "Simulated Log Returns")
        
    except Exception as e:
        print(f"[-] Execution failed inside statistics module: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()

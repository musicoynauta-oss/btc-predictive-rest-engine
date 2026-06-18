"""
Training Module - Fintech & Crypto Predictor
Fits a regularized Ridge model using rigorous time-series cross-validation.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error

def load_data(filepath: str) -> pd.DataFrame:
    """Loads processed features and ensures strict chronological order."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"[!] Processed data not found at {filepath}")
    df = pd.read_csv(filepath, parse_dates=['date']) 
    df = df.sort_values('date').reset_index(drop=True)
    return df

def prepare_features(df: pd.DataFrame):
    """
    Defines features (X) and target (y).
    Target: Next period's log returns (shifted backwards by 1).
    """
    # Feature matrix columns mapping processed indicators
    feature_cols = ['log_returns', 'rsi', 'macd_line', 'macd_signal', 'macd_hist']
    
    # Target definition: Shift tomorrow's log return to today's row
    df['target'] = df['log_returns'].shift(-1)
    
    # Drop rows containing NaNs created by the shifting operational boundary
    df_clean = df.dropna().copy()
    
    X = df_clean[feature_cols].values
    y = df_clean['target'].values
    
    return X, y, feature_cols

def calculate_directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculates the percentage of correctly predicted market directions (signs)."""
    true_direction = np.sign(y_true)
    pred_direction = np.sign(y_pred)
    
    # Ignore completely flat days (0.0) to prevent artificial metric inflation
    valid_indices = true_direction != 0
    if not np.any(valid_indices):
        return 0.0
        
    correct = np.sum(true_direction[valid_indices] == pred_direction[valid_indices])
    return float(correct / np.sum(valid_indices))

def train_and_evaluate():
    """Executes Walk-Forward validation and exports final production artifacts."""
    print("[*] Starting Quantitative Model Training Pipeline...")
    
    data_path = "data/processed/btc_usd_features.csv"
    df = load_data(data_path)
    X, y, feature_names = prepare_features(df)
    
    print(f"[+] Total samples available for training: {len(X)}")
    
    # Time-Series Cross Validation (5 sequential chronological splits)
    tscv = TimeSeriesSplit(n_splits=5)
    fold_metrics = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Scale strictly inside the fold boundaries to block look-ahead data leakage
        scaler = StandardScaler()

        # .fit_transform computes parameters (mean/std) STRICTLY from training window and scales it
        X_train_scaled = scaler.fit_transform(X_train) 
        # .transform forces frozen historical parameters onto out-of-sample data, blocking look-ahead bias
        X_test_scaled = scaler.transform(X_test)

        # Train Ridge Regression to control variance against correlated indicators
        model = Ridge(alpha=1)
        model.fit(X_train_scaled, y_train)
        
        preds = model.predict(X_test_scaled)
        
        # Quantitative validation metrics execution
        mae = mean_absolute_error(y_test, preds)
        dir_acc = calculate_directional_accuracy(y_test, preds)
        
        fold_metrics.append({'mae': mae, 'directional_accuracy': dir_acc})
        print(f"[+] Fold {fold+1} -> MAE: {mae:.6f} | Directional Accuracy: {dir_acc*100:.2f}%")
    
    avg_mae = np.mean([f['mae'] for f in fold_metrics])
    avg_dir_acc = np.mean([f['directional_accuracy'] for f in fold_metrics])
    print(f"\n[=] Cross-Validation Summary =")
    print(f"    Average Walk-Forward MAE: {avg_mae:.6f}")
    print(f"    Average Directional Accuracy: {avg_dir_acc*100:.2f}%")
    
    # Final production deployment fit over 100% of available records
    print("\n[*] Training final production model on full dataset...")
    final_scaler = StandardScaler()
    X_scaled = final_scaler.fit_transform(X)
    
    final_model = Ridge(alpha=1)
    final_model.fit(X_scaled, y)
    
    # Model and Scaler object persistence execution
    os.makedirs("models", exist_ok=True)
    joblib.dump(final_model, "models/model.pkl")
    joblib.dump(final_scaler, "models/scaler.pkl")
    print("[+] Production artifacts successfully saved in 'models/' directory.")

if __name__ == "__main__":
    train_and_evaluate()

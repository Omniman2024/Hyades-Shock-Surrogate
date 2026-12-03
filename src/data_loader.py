import os
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLS = ["Laser Energy (J)","Be Thickness (micron)","Be Gamma","Wall Opacity","Flux Limiter"]
TARGET_COL = "Breakout for Be (ns)"

def load_raw_excel(filepath):
    """Loads the 104 valid Hyades simulation runs from ShockBreakout.xls into a DataFrame"""
    df = pd.read_excel(filepath, sheet_name="Simulation Data", skiprows=1)
    df = df.dropna(subset=["Run #"])
    df = df[FEATURE_COLS + [TARGET_COL]].copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col])
    return df.reset_index(drop=True)

def save_clean_data(df, filepath):
    """Deletes any existing CSV and saves the cleaned DataFrame"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    df.to_csv(filepath, index=False)

def load_clean_data(filepath):
    """Loads the cleaned simulation CSV into a DataFrame"""
    return pd.read_csv(filepath)

def split_data(df, test_size=15, random_state=42):
    """Splits the 104 runs into 89 training and 15 test samples"""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
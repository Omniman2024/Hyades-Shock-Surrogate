import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import (FEATURE_COLS,TARGET_COL,load_raw_excel,save_clean_data,plot_input_pairplot)

RAW_PATH = os.path.join("data", "raw", "ShockBreakout.xls")
CLEAN_PATH = os.path.join("data", "processed", "simulation_clean.csv")
PLOT_PATH = os.path.join("results", "plots", "fig3_8_input_pairplot.png")

def main():
    """Cleans the raw Hyades Excel file and plots the input-space pairplot (Fig. 3.8)"""
    df = load_raw_excel(RAW_PATH)
    save_clean_data(df, CLEAN_PATH)
    plot_input_pairplot(df, FEATURE_COLS, TARGET_COL, PLOT_PATH)
    print(f"Cleaned data saved to {CLEAN_PATH} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"Fig. 3.8 saved to {PLOT_PATH}")

if __name__ == "__main__":
    main()
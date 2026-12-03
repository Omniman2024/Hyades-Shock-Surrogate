import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import (FEATURE_COLS,TARGET_COL,load_clean_data,load_model,compute_all_main_effects,plot_main_effects)

CLEAN_PATH = os.path.join("data", "processed", "simulation_clean.csv")
MODEL_PATH = os.path.join("results", "models", "rf_surrogate_200.pkl")
PLOT_PATH = os.path.join("results", "plots", "fig3_11_main_effects.png")

def main():
    """Computes main effects (Eq. 3.13) for all 5 inputs and plots Fig. 3.11"""
    df = load_clean_data(CLEAN_PATH)
    model = load_model(MODEL_PATH)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].values
    main_effects = compute_all_main_effects(model, X, FEATURE_COLS, n_grid=100)
    plot_main_effects(main_effects, y, PLOT_PATH)
    print("Main Effect Swings (max - min mean breakout time in ns):")
    for col in FEATURE_COLS:
        swing = main_effects[col]["mean"].max() - main_effects[col]["mean"].min()
        print(f"  {col}: {swing:.4f} ns")
    print(f"\nFig. 3.11 saved to {PLOT_PATH}")

if __name__ == "__main__":
    main()
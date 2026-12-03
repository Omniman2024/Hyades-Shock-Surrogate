import os
import sys
import pandas as pd
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import (load_clean_data,load_model,compute_calibration_grid,rejection_sample_calibration,plot_calibration_heatmap)

CLEAN_PATH = os.path.join("data", "processed", "simulation_clean.csv")
MODEL_PATH = os.path.join("results", "models", "rf_surrogate_200.pkl")
METRICS_PATH = os.path.join("results", "metrics.csv")
SAMPLES_PATH = os.path.join("results", "calibration_samples.csv")
PLOT_PATH = os.path.join("results", "plots", "fig3_12_calibration_heatmap.png")

def _save_csv(df, filepath):
    """Deletes any existing CSV and saves the DataFrame"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    df.to_csv(filepath, index=False)

def main():
    """Runs 2D inverse calibration (Eq. 3.14), rejection sampling, and plots Fig. 3.12"""
    df = load_clean_data(CLEAN_PATH)
    model = load_model(MODEL_PATH)
    sigma = float(pd.read_csv(METRICS_PATH)["test_sigma"].iloc[0])
    gamma_bounds = (df["Be Gamma"].min(), df["Be Gamma"].max())
    flux_bounds = (df["Flux Limiter"].min(), df["Flux Limiter"].max())
    wall_opacity_med = float(df["Wall Opacity"].median())
    gamma_vals, flux_vals, score_grid = compute_calibration_grid(model,gamma_bounds,flux_bounds,sigma=sigma,target_time=0.39,laser_energy=3820.0,be_thickness=20.16,wall_opacity=wall_opacity_med,n_grid=200)
    plot_calibration_heatmap(gamma_vals, flux_vals, score_grid, PLOT_PATH)
    samples_df = rejection_sample_calibration(model,gamma_bounds,flux_bounds,sigma=sigma,n_samples=200,target_time=0.39,laser_energy=3820.0,be_thickness=20.16,wall_opacity=wall_opacity_med,random_state=42)
    _save_csv(samples_df, SAMPLES_PATH)
    print(f"Calibration Settings: Target = 0.39 ns, Sigma = {sigma:.5f} ns, Wall Opacity = {wall_opacity_med:.3f}")
    print(f"Max Grid Score: {score_grid.max():.4f}")
    print("\nRejection Sampling Summary (200 accepted pairs):")
    print(samples_df[["Be Gamma", "Flux Limiter", "Predicted Breakout (ns)", "Score"]].describe().loc[["mean", "std", "min", "max"]])
    print(f"\nSamples saved to {SAMPLES_PATH}")
    print(f"Fig. 3.12 saved to {PLOT_PATH}")

if __name__ == "__main__":
    main()
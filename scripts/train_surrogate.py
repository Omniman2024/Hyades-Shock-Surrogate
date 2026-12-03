import os
import sys
import pandas as pd
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import (FEATURE_COLS,load_clean_data,split_data,compute_oob_curve,train_forest,evaluate_model,get_feature_importances,save_model,plot_oob_convergence,plot_parity)

CLEAN_PATH = os.path.join("data", "processed", "simulation_clean.csv")
MODEL_PATH = os.path.join("results", "models", "rf_surrogate_200.pkl")
METRICS_PATH = os.path.join("results", "metrics.csv")
IMPORTANCE_PATH = os.path.join("results", "feature_importances.csv")
OOB_PLOT_PATH = os.path.join("results", "plots", "fig3_9_oob_convergence.png")
PARITY_PLOT_PATH = os.path.join("results", "plots", "fig3_10_parity_plot.png")

def _save_csv(df, filepath):
    """Deletes any existing CSV and saves the DataFrame."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    df.to_csv(filepath, index=False)

def main():
    """Trains the 200-tree Random Forest, exports metrics/importances, and plots Figs. 3.9 and 3.10"""
    df = load_clean_data(CLEAN_PATH)
    X_train, X_test, y_train, y_test = split_data(df, test_size=15, random_state=42)
    n_trees, oob_errors = compute_oob_curve(X_train, y_train, max_trees=200, step=5, random_state=42)
    plot_oob_convergence(n_trees, oob_errors, OOB_PLOT_PATH)
    model = train_forest(X_train, y_train, n_estimators=200, random_state=42)
    save_model(model, MODEL_PATH)
    metrics = evaluate_model(model, X_train, y_train, X_test, y_test)
    _save_csv(pd.DataFrame([metrics]), METRICS_PATH)
    imp_df = get_feature_importances(model, FEATURE_COLS)
    _save_csv(imp_df, IMPORTANCE_PATH)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    plot_parity(y_train, y_train_pred, y_test, y_test_pred, PARITY_PLOT_PATH)
    print("Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}")
    print("\nFeature Importances (Table 3.2):")
    print(imp_df.to_string(index=False))
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Plots saved to {OOB_PLOT_PATH} and {PARITY_PLOT_PATH}")

if __name__ == "__main__":
    main()
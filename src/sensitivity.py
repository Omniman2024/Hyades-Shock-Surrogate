import numpy as np

def compute_main_effect(model, X, col_name, n_grid=100):
    """Computes the mean prediction and std (Eq. 3.13) across a variable's range"""
    grid = np.linspace(X[col_name].min(), X[col_name].max(), n_grid)
    means = np.zeros(n_grid)
    stds = np.zeros(n_grid)
    X_temp = X.copy()
    for i, val in enumerate(grid):
        X_temp[col_name] = val
        preds = model.predict(X_temp)
        means[i] = np.mean(preds)
        stds[i] = np.std(preds)
    return grid, means, stds

def compute_all_main_effects(model, X, feature_names, n_grid=100):
    """Computes main effects for every feature and returns them in a dictionary"""
    results = {}
    for col in feature_names:
        grid, means, stds = compute_main_effect(model, X, col, n_grid=n_grid)
        results[col] = {"grid": grid, "mean": means, "std": stds}
    return results
import os
import numpy as np
import matplotlib.pyplot as plt

def _save_fig(fig, filepath):
    """Deletes any existing plot and saves the new figure"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    fig.savefig(filepath, dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_input_pairplot(df, feature_cols, target_col, filepath):
    """Reproduces Fig. 3.8: 5x5 pairplot shaded darker for shorter breakout times"""
    n = len(feature_cols)
    y = df[target_col].values
    fig, axes = plt.subplots(n, n, figsize=(11, 11))
    fig.subplots_adjust(wspace=0.0, hspace=0.0)
    bounds = {"Laser Energy (J)": (3600, 4000),"Be Thickness (micron)": (18.0, 22.0),"Be Gamma": (1.40, 1.75),"Wall Opacity": (0.70, 1.30),"Flux Limiter": (0.050, 0.075)}
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            x_col, y_col = feature_cols[j], feature_cols[i]
            x_vals, y_vals = df[x_col].values, df[y_col].values
            if i == j:
                counts, edges = np.histogram(x_vals, bins=16, range=bounds[x_col])
                y_min, y_max = bounds[y_col]
                scaled_heights = y_min + (counts / counts.max()) * (y_max - y_min) * 0.95
                ax.bar(edges[:-1],scaled_heights - y_min,width=np.diff(edges),bottom=y_min,align="edge",color="dimgray",edgecolor="none")
            else:
                ax.scatter(x_vals, y_vals, c=y, cmap="bone", s=18, edgecolors="none")
            ax.set_xlim(bounds[x_col])
            ax.set_ylim(bounds[y_col])
            for spine in ax.spines.values():
                spine.set_linewidth(1.4)
            if i < n - 1:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", length=0)
            else:
                ax.set_xlabel(x_col, fontsize=9)
                ax.tick_params(axis="x", labelsize=7, rotation=90)
            if j > 0:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)
            else:
                ax.set_ylabel(y_col, fontsize=9)
                ax.tick_params(axis="y", labelsize=7)
    _save_fig(fig, filepath)

def plot_oob_convergence(n_trees, oob_errors, filepath):
    """Reproduces Fig. 3.9: log-scale OOB error versus number of trees"""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.semilogy(n_trees, oob_errors, color="tab:blue", linewidth=1.5)
    ax.set_xlabel("Number of Trees in Forest")
    ax.set_ylabel("OOB Error")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save_fig(fig, filepath)

def plot_parity(y_train, y_train_pred, y_test, y_test_pred, filepath):
    """Reproduces Fig. 3.10: predicted versus actual breakout times with 45-degree line"""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(y_train, y_train_pred, s=16, color="tab:blue", label="Train", zorder=3)
    ax.scatter(y_test, y_test_pred, s=45, marker="^", color="tab:orange", label="Test", zorder=4)
    ax.plot([0.30, 0.55], [0.30, 0.55], color="tab:green", linewidth=1.3, zorder=2)
    ax.set_xlim(0.29, 0.56)
    ax.set_ylim(0.29, 0.56)
    ax.set_xlabel("True Value (ns)")
    ax.set_ylabel("Model Prediction (ns)")
    ax.legend(loc="upper left", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save_fig(fig, filepath)

def plot_main_effects(main_effects, y_all, filepath):
    """Reproduces Fig. 3.11: 3x2 grid of main effects (+/-1 std) and breakout histogram"""
    plot_order = ["Laser Energy (J)","Be Thickness (micron)","Be Gamma","Flux Limiter","Wall Opacity"]
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 11.5))
    for ax, col in zip(axes.flat[:5], plot_order):
        grid = main_effects[col]["grid"]
        mean = main_effects[col]["mean"]
        std = main_effects[col]["std"]
        ax.plot(grid, mean, color="tab:blue", linewidth=1.5)
        ax.plot(grid, mean + std, color="gray", linestyle="--", linewidth=1.2)
        ax.plot(grid, mean - std, color="gray", linestyle="--", linewidth=1.2)
        ax.set_xlabel(col)
        ax.set_ylabel("Breakout time (ns)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax_hist = axes[2, 1]
    ax_hist.hist(y_all, bins=10, color="#4d4d4d", edgecolor="none")
    ax_hist.set_xlabel("Breakout time (ns)")
    ax_hist.set_ylabel("Frequency")
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, filepath)

def plot_calibration_heatmap(gamma_vals, flux_vals, score_grid, filepath):
    """Reproduces Fig. 3.12: 2D calibration score heatmap over Be Gamma and Flux Limiter"""
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    extent = [gamma_vals.min(), gamma_vals.max(), flux_vals.min(), flux_vals.max()]
    im = ax.imshow(score_grid,origin="lower",aspect="auto",extent=extent,cmap="bone_r",vmin=0.2,vmax=1.0)
    ax.set_xlabel("Be Gamma")
    ax.set_ylabel("Flux Limiter")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.colorbar(im, ax=ax)
    _save_fig(fig, filepath)
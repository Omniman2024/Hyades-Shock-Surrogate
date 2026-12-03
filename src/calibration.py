import numpy as np
import pandas as pd

def compute_calibration_grid(model,gamma_bounds,flux_bounds,sigma,target_time=0.39,laser_energy=3820.0,be_thickness=20.16,wall_opacity=1.0,n_grid=200):
    """Evaluates the calibration score (Eq. 3.14) on a 2D grid of Be Gamma and Flux Limiter"""
    gamma_vals = np.linspace(gamma_bounds[0], gamma_bounds[1], n_grid)
    flux_vals = np.linspace(flux_bounds[0], flux_bounds[1], n_grid)
    G, F = np.meshgrid(gamma_vals, flux_vals)
    grid_df = pd.DataFrame({"Laser Energy (J)": laser_energy,"Be Thickness (micron)": be_thickness,"Be Gamma": G.ravel(),"Wall Opacity": wall_opacity,"Flux Limiter": F.ravel()})
    preds = model.predict(grid_df)
    scores = np.exp(-((preds - target_time) ** 2) / (sigma ** 2))
    score_grid = scores.reshape(n_grid, n_grid)
    return gamma_vals, flux_vals, score_grid

def rejection_sample_calibration(model,gamma_bounds,flux_bounds,sigma,n_samples=200,target_time=0.39,laser_energy=3820.0,be_thickness=20.16,wall_opacity=1.0,random_state=42):
    """Draws calibrated (Be Gamma, Flux Limiter) pairs using rejection sampling"""
    np.random.seed(random_state)
    accepted = []
    while len(accepted) < n_samples:
        batch_size = max(500, n_samples * 5)
        gammas = np.random.uniform(gamma_bounds[0], gamma_bounds[1], size=batch_size)
        fluxes = np.random.uniform(flux_bounds[0], flux_bounds[1], size=batch_size)
        u = np.random.uniform(0.0, 1.0, size=batch_size)
        batch_df = pd.DataFrame({"Laser Energy (J)": laser_energy,"Be Thickness (micron)": be_thickness,"Be Gamma": gammas,"Wall Opacity": wall_opacity,"Flux Limiter": fluxes})
        preds = model.predict(batch_df)
        scores = np.exp(-((preds - target_time) ** 2) / (sigma ** 2))
        mask = scores > u
        for g, f, p, s in zip(gammas[mask], fluxes[mask], preds[mask], scores[mask]):
            accepted.append({"Be Gamma": g,"Flux Limiter": f,"Predicted Breakout (ns)": p,"Score": s})
            if len(accepted) == n_samples:
                break
    return pd.DataFrame(accepted)
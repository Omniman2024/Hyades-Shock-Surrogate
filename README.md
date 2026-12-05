# Hyades Shock Breakout Surrogate Modeling & Inverse Calibration

A modular Python pipeline for building a **Random Forest surrogate model** of the *Hyades* radiation-hydrodynamics physics code, performing global sensitivity analysis, and calibrating unknown simulation parameters against experimental data—reproducing **McClarren's *Machine Learning for Engineers* (Chapter 3, Sections 3.4 & 3.4.1)**.

Instead of running expensive, mesh-sensitive hydrodynamics simulations for every parameter combination, this project trains a 200-tree Random Forest on **104 Hyades simulations** of a laser-driven shock wave crossing a ~20 µm beryllium (Be) disc, then uses the fast surrogate to rank physical vs. numerical sensitivities and inversely calibrate simulator parameters to match a real experimental shock breakout measurement.

---

## Physical System & Methodology

In the target high-energy-density physics experiment, a laser pulse hits a thin beryllium (Be) disc, driving a shock wave through the material. The quantity of interest is the **shock breakout time** (in nanoseconds)—the exact instant the shock exits the back of the disc.

* **Dataset (`ShockBreakout.xls`):** 104 Hyades simulation runs across **5 independent variables**:
  * *Physical experimental parameters:* `Laser Energy (J)` and `Be Thickness (micron)` 
  * *Simulation calibration/tuning parameters:* `Be Gamma` , `Wall Opacity` and `Flux Limiter`
  * *Target output:* `Breakout for Be (ns)`
* **Surrogate Model**:
  * 89 training / 15 test split 
  * 200-tree `RandomForestRegressor` validated via Out-of-Bag (OOB) fraction of variance unexplained ($1 - R^2_{\text{OOB}}$)
  * Mean Absolute Error (MAE) :  $$\qquad \text{MAE} = \frac{1}{N}\sum_{i=1}^{N} \left\vert{}\hat{y}_i - y_i\right\vert{}$$
  * Mean Absolute Percentage Error (MAPE) :  $$\qquad \text{MAPE} = \frac{100\%}{N}\sum_{i=1}^{N} \frac{\left\vert{}\hat{y}_i - y_i\right\vert{}}{\vert{}y_i\vert{}}$$
* **Sensitivity Analysis (Main Effects):** To isolate how a single input $x_j$ drives breakout time independently of the others, we sweep $x_j$ across its domain while averaging the surrogate's predictions over all 104 observed combinations of the remaining four variables.
* **Inverse Calibration & Rejection Sampling**:
  * Fixed experimental conditions (`Laser Energy = 3820 J`, `Be Thickness = 20.16 µm`, and `Wall Opacity = 1.000` median)
  * Varying experimental conditions $200 \times 200$ grid of `(Be Gamma, Flux Limiter)`pairs 
  * A Gaussian likelihood anchored on the empirical test residual standard deviation ( $\sigma = 0.01212\text{ ns}$ ) and 
target breakout time ( $y_{\text{exp}} = 0.39\text{ ns}$ ) :  $$\text{score}(\mathbf{x}) = \exp\!\left(-\frac{\left(f(\mathbf{x}) - 0.39\right)^2}{\sigma^2}\right)$$

Candidate parameter pairs for follow-up physics simulations are then drawn from this score surface via **rejection sampling** accepting uniform draws where $\text{score}(\mathbf{x}) > u$, with $u \sim \mathcal{U}(0, 1)$.

---

## Repository Structure


```text
hyades-shock-surrogate/
├── data/
│   ├── raw/
│   │   └── ShockBreakout.xls            # Original 104-run Hyades dataset
│   └── processed/
│       └── simulation_clean.csv         # Cleaned 104-row, 6-column dataset
├── results/
│   ├── models/
│   │   └── rf_surrogate_200.pkl         # Serialized 200-tree Random Forest
│   ├── plots/
│   │   ├── fig3_8_input_pairplot.png
│   │   ├── fig3_9_oob_convergence.png
│   │   ├── fig3_10_parity_plot.png
│   │   ├── fig3_11_main_effects.png
│   │   └── fig3_12_calibration_heatmap.png
│   ├── calibration_samples.csv          # 200 rejection-sampled parameter pairs
│   ├── feature_importances.csv          # Table of variable importances
│   └── metrics.csv                      # Train/test MAE, MAPE, OOB error, sigma
├── scripts/
│   ├── prepare_data.py                  # Step 1: Clean Excel data & plot Fig. 3.8
│   ├── train_surrogate.py               # Step 2: OOB sweep, train RF & plot Figs. 3.9–3.10
│   ├── run_sensitivity.py               # Step 3: Compute main effects & plot Fig. 3.11
│   └── run_calibration.py               # Step 4: 2D calibration grid, rejection sampling & Fig. 3.12
├── src/
│   ├── __init__.py
│   ├── data_loader.py                   # Excel cleaning, CSV I/O & 89/15 split
│   ├── surrogate.py                     # OOB sweep, RF training, metrics & pickle I/O
│   ├── sensitivity.py                   # Main-effects mean & ±1σ computation
│   ├── calibration.py                   # 200×200 likelihood grid & rejection sampling
│   └── visualizer.py                    # Pure Matplotlib plotting suite (Figs. 3.8–3.12)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Results and Discussion

### 1. Input-Space Exploration (Fig. 3.8)

![Input Parameter Pairplot](results/plots/fig3_8_input_pairplot.png)

> **Figure 3.8 — Exploring the 104 Hyades Simulation Runs:** Each box on the diagonal shows a histogram of how evenly one input parameter was sampled across its range. Every off-diagonal box plots two parameters against each other, with each dot representing one simulation—**darker dots mean a faster (shorter) shock breakout time**. Even before building any ML model, a clear dark-to-light gradient appears along the **Be Gamma** and **Be Thickness** axes, hinting that those two variables control breakout time far more than the others.

---

### 2. Surrogate Model Convergence & Validation (Figs. 3.9 & 3.10)

| Metric | Textbook (Section 3.4) |  Reproduction |
| :--- | :---: | :---: |
| **Train MAE (ns)** | — | `0.00376` |
| **Test MAE (ns)** | `0.013` | **`0.00962`** |
| **Train MAPE (%)** | — | `0.94%` |
| **Test MAPE (%)** | `3.35%` | **`2.45%`** |
| **Test Residual $\sigma$ (ns)** | `0.01566` | `0.01212` |
| **OOB Error ($`1 - R^2_{\text{OOB}}`$)** | `< 0.10` | `0.06676` |

| Out-of-Bag Error Convergence (Fig. 3.9) | Predicted vs. True Parity Plot (Fig. 3.10) |
| :---: | :---: |
| ![OOB Convergence](results/plots/fig3_9_oob_convergence.png) | ![Parity Plot](results/plots/fig3_10_parity_plot.png) |

> **Figure 3.9 (Left) — How Many Trees Do We Need?** Out-of-Bag (OOB) error measures how accurately the forest predicts data points each individual tree never saw during training. The error drops sharply from 1 to ~25 trees and flattens out well before 200 trees, proving that a 200-tree forest is stable and converged.
>
> **Figure 3.10 (Right) — How Accurate Is the Surrogate?** Every point compares the Random Forest's predicted breakout time (y-axis) against the actual Hyades physics simulation (x-axis). A perfect model sits directly on the green diagonal line. Both the 89 training points (blue circles) and the 15 unseen test simulations (orange triangles) hug the diagonal tightly.

---

### 3. Global Sensitivity Analysis & Main Effects (Fig. 3.11)

| Input Variable | Textbook Importance  | Reproduced Importance | Main-Effect Swing (max − min) |
| :--- | :---: | :---: | :---: |
| **Be Gamma** | `0.731` | **`0.7426`** | **`0.1007 ns`** |
| **Be Thickness (micron)** | `0.188` | **`0.1773`** | **`0.0473 ns`** |
| **Flux Limiter** | `0.058` | **`0.0580`** | `0.0205 ns` |
| **Wall Opacity** | `0.013` | `0.0123` | `0.0011 ns` |
| **Laser Energy (J)** | `0.010` | `0.0098` | `0.0034 ns` |

![Main Effects Grid](results/plots/fig3_11_main_effects.png)

> **Figure 3.11 — Which Inputs Actually Move the Needle?** Each line plot isolates one input parameter and shows how the **average predicted breakout time** (solid blue line) changes as that parameter varies across its full range, while the dashed gray lines show the $\pm 1\sigma$ spread caused by all other parameters. A **steep slope** means strong influence (**Be Gamma** shifts breakout time by **0.1007** ns, and thicker **Be** delays it by **0.0473** ns), whereas a **flat line** (**Laser Energy** and **Wall Opacity**) means changing that parameter has almost no effect. The bottom-right histogram shows the overall distribution of all 104 simulated breakout times.

---

### 4. Inverse Calibration & Rejection Sampling (Fig. 3.12)

*Calibration target: `Breakout Time = 0.39 ns` at `Laser Energy = 3820 J`, `Be Thickness = 20.16 µm`, `Wall Opacity = 1.000` (median), using test residual* $\sigma = 0.01212\text{ ns}$ *(Max Grid Score = 1.0000).*

| Rejection Sampling Summary (200 Accepted Pairs) | Mean | Std Dev | Min | Max |
| :--- | :---: | :---: | :---: | :---: |
| **Be Gamma** | `1.6126` | `0.0550` | `1.5091` | `1.7393` |
| **Flux Limiter** | `0.0605` | `0.0078` | `0.0501` | `0.0747` |
| **Predicted Breakout (ns)** | **`0.3895`** | `0.0098` | `0.3658` | `0.4150` |
| **Calibration Score** | `0.6385` | `0.3120` | `0.0142` | `1.0000` |

![Calibration Heatmap](results/plots/fig3_12_calibration_heatmap.png)

> **Figure 3.12 — Finding the Simulator's "Sweet Spot" for a Real Experiment:** Instead of guessing which internal physics knobs (`Be Gamma` and `Flux Limiter`) make Hyades match a real **0.39** ns laser shot, we evaluated our surrogate across **40,000** parameter combinations ($200 \times 200$ grid) in under a second. **Darker regions indicate parameter combinations whose predicted breakout time matches 0.39 ns  most closely** (score near `1.0`). The darkest, highest-confidence plateau sits around `Be Gamma` ≈ **1.59–1.66** and `Flux Limiter` ≈ **0.050–0.057**, giving physicists a targeted region for follow-up simulations.

---

## Key Takeaways

1. **High-Accuracy Surrogate from Small Data:** With only 89 training simulations, a 200-tree Random Forest emulates a complex radiation-hydrodynamics code to within **2.45% MAPE (0.00962 ns MAE)**—turning hours of manual physics simulations into millisecond evaluations.
2. **Physics & Tuning Dominance:** Feature importances and main-effect curves agree quantitatively: `Be Gamma` accounts for **74.3%** of the model's explanatory power (**0.1007** ns swing), followed by `Be Thickness` (**17.7%**, **0.0473** ns swing) and `Flux Limiter` (**5.8%**, **0.0205** ns swing). `Laser Energy` and `Wall Opacity` contribute ~1% each across their sampled ranges, justifying holding `Wall Opacity` fixed at its median (**1.000**) during calibration.
3. **Dimensionality Reduction for Inverse Calibration:** Because `Wall Opacity` is negligible, the 3D calibration problem collapses cleanly to a 2D search over `(Be Gamma, Flux Limiter)`. Rejection sampling from Eq. (3.14) concentrates 200 candidate parameter sets around `Be Gamma` = **1.613 ± 0.055** and `Flux Limiter` = **0.0605 ± 0.0078**, hitting a mean predicted breakout time of **0.3895 ns** (within **0.0005** ns of the **0.39** ns experimental target).

---

## How to Run This Project

### 1. Clone the Repository
```bash
git clone [https://github.com/Omniman2024/hyades-shock-surrogate.git](https://github.com/Omniman2024/hyades-shock-surrogate.git)
cd hyades-shock-surrogate
```

---

### 2. Install Dependencies
Install the core packages (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `xlrd`) from `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

### 3. Run the Pipeline

Run the scripts in order from the **project root directory** (every script automatically deletes previous output files before writing fresh ones):

#### Step 1: Clean Raw Simulation Data & Plot Fig. 3.8
Parses the 104 valid Hyades simulation runs from `data/raw/ShockBreakout.xls`, saves `simulation_clean.csv`, and generates the 5×5 input-space pairplot.
```bash
python scripts/prepare_data.py
```

#### Step 2: Train Surrogate Model & Plot Figs. 3.9–3.10
Performs the 89/15 train-test split, runs the OOB error convergence sweep, trains and pickles the 200-tree Random Forest, exports metrics and Table 3.2 feature importances, and generates the OOB and parity plots.
```bash
python scripts/train_surrogate.py
```

#### Step 3: Run Global Sensitivity Analysis & Plot Fig. 3.11
Loads the cleaned dataset and saved 200-tree model, computes Eq. (3.13) main effects with $\pm 1\sigma$ uncertainty bands across all 5 inputs, and generates the 3×2 main-effects figure.
```bash
python scripts/run_sensitivity.py
```

#### Step 4: Run Inverse Calibration & Plot Fig. 3.12
Evaluates the Eq. (3.14) calibration score on a $200 \times 200$ `(Be Gamma, Flux Limiter)` grid using the empirical test residual $\sigma$, plots the calibration heatmap, and saves 200 rejection-sampled parameter pairs.
```bash
python scripts/run_calibration.py
```

#### Run Everything at Once
```bash
python scripts/prepare_data.py && python scripts/train_surrogate.py && python scripts/run_sensitivity.py && python scripts/run_calibration.py
```

---

### 5. Generated Outputs

After running the full pipeline, the following files are created locally:

* **Processed Dataset (`.csv`):**
  * `data/processed/simulation_clean.csv`
* **Trained Surrogate Model (`.pkl`):**
  * `results/models/rf_surrogate_200.pkl`
* **Metrics, Importances & Calibration Samples (`.csv`):**
  * `results/metrics.csv`
  * `results/feature_importances.csv`
  * `results/calibration_samples.csv`
* **Plots (`.png`):**
  * `results/plots/fig3_8_input_pairplot.png`
  * `results/plots/fig3_9_oob_convergence.png`
  * `results/plots/fig3_10_parity_plot.png`
  * `results/plots/fig3_11_main_effects.png`
  * `results/plots/fig3_12_calibration_heatmap.png`

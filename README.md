# QAOA Causal-DST Verification Toolkit

A research-oriented toolkit for **QAOA (Quantum Approximate Optimization Algorithm) causal discrete shift transforms (causal DST)**, designed to systematically verify the **exactness of gradient rules, spectral bandwidth support, shot-noise variance behavior, and geometry-driven complexity scaling**.

This repository is useful when you want to:

- verify the consistency between layer-wise DST and gate-level PSR,
- study both `gamma` and `beta` parameter slices,
- analyze exactness boundaries under integer, non-integer rational, and irrational weights,
- evaluate how RMSE scales with measurement budget under shot noise,
- and compare the setup complexity of QAOA gradient estimation using graph geometry and local bandwidth bounds.

---

## Highlights

- **Full support for both `gamma` and `beta` sectors**  
  The toolkit covers not only cost-side (`gamma`) analysis, but also mixer-side (`beta`) bandwidth bounds, DST rules, and PSR baselines.

- **Full-gradient verification**  
  In addition to single-layer and single-parameter checks, the repository supports consistency tests for the full gradient `(\nabla_\gamma F, \nabla_\beta F)`.

- **Rational frequency-lattice compression**  
  `dst_mode="auto"` can automatically infer a rational frequency lattice from local spectral spacing, so the workflow is no longer restricted to integer spectra or older gcd-only logic.

- **Stricter spectral diagnostics**  
  FFT-based checks for one-parameter slices use the **correct fundamental period** matched to the lattice step, which prevents distorted support judgments.

- **Built-in exactness-boundary experiments**  
  You can directly compare certification behavior across integer, non-integer rational, and irrational weight regimes.

- **Geometry-aware scaling analysis**  
  The code supports setup-scaling comparisons on 1D chains, 2D grids, and random d-regular graphs, making it straightforward to visualize the complexity gap between DST and standard PSR.

---

## Repository Structure

```text
.
├── qaoa_causal_dst_refined.py              # Core implementation: bandwidth bounds, DST, PSR, simulator, experiments, plotting
└── qaoa_causal_dst_integrated_complete.ipynb
                                            # Integrated notebook: from examples to full verification workflows
```

---

## Core Capabilities

### 1. Graph and Weight Construction

The repository provides common graph families and multiple weight models:

- `build_path_graph`
- `build_cycle_graph`
- `build_grid_graph`
- `build_er_graph`
- `build_random_regular_graph`
- `make_integer_weights`
- `make_real_weights`
- `make_rational_weights`
- `make_irrational_weights`

### 2. Geometry-Based Bandwidth Bounds

Local bandwidth estimation is supported through line-graph balls and induced-vertex regions:

- `line_graph_contact_bandwidth_bound`: bandwidth bound for the `gamma` direction
- `mixer_parameter_bandwidth_bound`: bandwidth bound for the `beta` direction
- `bandwidth_bound`: unified entry point

### 3. DST Rule Construction and Compression

- `dst_I_weights`
- `dst_rule_from_bandinfo`
- `dst_parameters_from_band`

Main modes:

- `dst_mode="paper"`: preserves the integer-lattice style used in the main paper presentation
- `dst_mode="gcd"`: keeps compatibility with the older integer-spectrum compression logic
- `dst_mode="auto"`: recommended mode, automatically handling integer and rational frequency lattices

### 4. QAOA State-Vector Simulation

- `qaoa_forward`
- `expect_C`
- `expect_F`
- `gamma_slice`
- `beta_slice`
- `parameter_slice`

### 5. PSR and DST Gradient Estimation

- `grad_psr_gatelevel`
- `grad_psr_gatelevel_beta`
- `grad_psr_full`
- `grad_dst_layer`
- `grad_dst_all_gammas`
- `grad_dst_all_betas`
- `grad_dst_full`

### 6. Experiments and Visualization

- `experiment_equivalence_all_layers`
- `experiment_equivalence_full_gradient`
- `spectrum_check_slice`
- `variance_experiment`
- `variance_scaling_curve`
- `plot_variance_scaling_curve`
- `run_scaling_analysis`
- `compute_equiv_data`
- `plot_equiv_scatter`
- `exactness_boundary_suite`
- `demo_all`

---

## Installation

This README is written under the assumption that you want to **install the latest stable versions of all dependencies**, without pinning exact package versions.

### Recommended Environment

Use a modern Python environment and install dependencies inside a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install numpy networkx matplotlib jupyterlab ipykernel
```

If you only want to run the core experiments in the `.py` file, `numpy`, `networkx`, and `matplotlib` are sufficient.  
If you also want to run the integrated notebook directly, install `jupyterlab` and `ipykernel` as well.

---

## Quick Start

### Option 1: Run the Notebook

```bash
jupyter lab
```

Then open:

```text
qaoa_causal_dst_integrated_complete.ipynb
```

The notebook already assembles a full workflow, including:

1. constructing example graph instances,
2. exactness checks for `gamma`, `beta`, and full gradients,
3. spectral-support checks for one-parameter slices,
4. shot-noise RMSE scaling on fixed instances,
5. integer / rational / irrational boundary experiments,
6. geometry-driven setup-scaling plots,
7. and representative PSR vs DST scatter comparisons.

### Option 2: Use the Python Module Directly

```python
import qaoa_causal_dst_refined as mod

G = mod.build_random_regular_graph(14, d=3, seed=123, ensure_connected=True)
W = mod.make_integer_weights(G, low=1, high=3, seed=101)

# gamma-side exactness
err_gamma = mod.experiment_equivalence_all_layers(
    G,
    p=3,
    trials=5,
    weights=W,
    dst_mode="auto",
    param_type="gamma",
    seed=1234,
)

# beta-side exactness
err_beta = mod.experiment_equivalence_all_layers(
    G,
    p=3,
    trials=5,
    weights=W,
    dst_mode="auto",
    param_type="beta",
    seed=1234,
)

# full-gradient exactness
err_full = mod.experiment_equivalence_full_gradient(
    G,
    p=3,
    trials=5,
    weights=W,
    dst_mode="auto",
    seed=1234,
)

print({
    "max_abs_error_gamma": err_gamma,
    "max_abs_error_beta": err_beta,
    "max_abs_error_full": err_full,
})
```

---

## A Minimal Workflow

The following is a typical research workflow for this repository:

```python
import qaoa_causal_dst_refined as mod

# 1) Build a graph and choose weights
G = mod.build_path_graph(16)
W = mod.make_integer_weights(G, low=1, high=3, seed=101)

# 2) Inspect the graph structure
mod.plot_graph_with_weights(G, W, title="Path graph with integer weights")

# 3) Compare gamma / beta exactness
mod.experiment_equivalence_all_layers(
    G, p=3, trials=4, weights=W, dst_mode="auto",
    param_type="gamma", seed=1234
)
mod.experiment_equivalence_all_layers(
    G, p=3, trials=4, weights=W, dst_mode="auto",
    param_type="beta", seed=1234
)

# 4) Check whether spectral support stays within the geometric bandwidth bound
mod.spectrum_check_slice(
    G, p=3, ell=1, param_type="gamma", weights=W,
    dst_mode="auto", seed=1234
)

# 5) Study variance and RMSE under measurement noise
curve = mod.variance_scaling_curve(
    G,
    p=3,
    ell=1,
    param_type="gamma",
    weights=W,
    dst_mode="auto",
    shot_budgets=(4000, 8000, 16000, 32000),
    repeats=80,
    sigma=1.0,
    seed=1234,
    fixed_instance=True,
)
mod.plot_variance_scaling_curve(curve)

# 6) Run geometry-dominated setup-scaling analysis
mod.run_scaling_analysis(
    p=6,
    dst_mode="auto",
    metric="full_gradient",
    seed=1234,
    show=True,
)
```

---

## Recommended Reading Order

If this is your first time entering the project, the following order is a good starting point:

1. Start with `qaoa_causal_dst_integrated_complete.ipynb` to build an overall picture of the experimental workflow.
2. Then inspect the following sections in `qaoa_causal_dst_refined.py`:
   - bandwidth bounds,
   - DST rule construction,
   - QAOA state-vector simulation,
   - PSR / DST gradient comparison,
   - variance experiments and scaling analysis.
3. Finally, swap in your own graph families, weight models, `p`, `dst_mode`, and experiment settings.

---

## How to Interpret the Results

### If you care about whether DST is exact

Focus on:

- `experiment_equivalence_all_layers`
- `experiment_equivalence_full_gradient`
- `exactness_boundary_suite`

### If you care about whether the frequency support really stays inside the bandwidth bound

Focus on:

- `spectrum_check_slice`

### If you care about how measurement budget affects gradient-estimation error

Focus on:

- `variance_experiment`
- `variance_scaling_curve`
- `plot_variance_scaling_curve`

### If you care about why DST uses fewer setups than standard PSR

Focus on:

- `scaling_cost_single_component`
- `scaling_costs_all_gammas`
- `scaling_costs_all_betas`
- `scaling_costs_full_gradient`
- `run_scaling_analysis`

---

## Important Notes

- This project uses **state-vector simulation**, so it is best suited to relatively small systems.
- The code sets `MAX_QAOA_N = 22`, which limits the system size that can be simulated directly.
- `dst_mode="auto"` is currently the most practical default because it supports rational frequency lattices beyond purely integer settings.
- For **generic irrational weights**, there is no guaranteed certifiable exact DST-I rule under `exact=True`; this is precisely the boundary highlighted by `exactness_boundary_suite`.
- The geometry-scaling functions depend mainly on the bandwidth bounds themselves, so they are well suited for studying **complexity trends** even when full state-vector simulation is not practical.

---

## Suggested Entry Points for Paper Reproduction

If you only want to reproduce the main results quickly, start from these functions:

```python
mod.experiment_equivalence_all_layers(...)
mod.experiment_equivalence_full_gradient(...)
mod.spectrum_check_slice(...)
mod.variance_scaling_curve(...)
mod.run_scaling_analysis(...)
mod.exactness_boundary_suite(...)
```

---

## One-Sentence Summary

This repository is not a general-purpose QAOA optimization framework. It is a research toolkit for systematically studying the **verifiability, interpretability, and complexity advantages of causal DST gradient rules**.

If your goal is to test whether **geometric locality plus rational frequency-lattice structure** is sufficient to support exact gradient estimation with low setup complexity, this repository gives you a direct starting point.

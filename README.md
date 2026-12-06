# QAOA Causal-PSR Verification and Revision Benchmark Toolkit

A research-oriented toolkit for **QAOA (Quantum Approximate Optimization Algorithm) causal parameter-shift rules (`causal PSR`, combining local line-graph bandwidth bounds with variance-minimal equidistant PSR, alongside `causal DST-I`)**, designed to verify the **exactness of shared-parameter gradient rules, spectral bandwidth support, projective shot-noise variance scaling, noncommuting objective Hamiltonians, and end-to-end finite-shot optimization**.

---

## Repository Structure

```text
.
├── qaoa_causal_dst_refined.py              # Core module: causal bandwidth bounds, DST-I, PSR, simulator, boundary checks
├── run_prr_revision_benchmarks.py          # Standalone benchmark & figure-generation suite for PRR LR20293W
├── prr_revision_benchmark_results.json     # Complete numerical benchmark log
├── qaoa_causal_dst_integrated_complete.ipynb
└── LICENSE
```

---

## Reproducing All Manuscript & Supplemental Figures and Benchmarks

Install dependencies in a standard Python 3.10+ environment (`networkx==3.2.1` preserves the exact graph edge ordering used in the archived random-regular benchmarks):

```bash
pip install numpy scipy matplotlib "networkx==3.2.1"
```

To regenerate all five publication figures (`figure2.pdf`, `figure3.pdf`, `figureS1_full_scaling.pdf`, `figureS2_rmse_panels.pdf`, `figureS3_noisy_opt_detail.pdf` under `figures/`) directly from the saved JSON benchmark log:

```bash
python run_prr_revision_benchmarks.py --replot-from-json
```

To run the complete simulation suite from scratch (circuit-setting scaling at `p=6`, integer-weight exactness validation, SM Tables S1–S2 dual-column exactness & spectral-boundary tests, SM Table S3 noncommuting TFIM and XYZ+TF exactness validation, SM Table S4 projective multinomial RMSE benchmarks including without-replacement Stochastic PSR and SPSA, and SM Table S5 20-initialization finite-shot QAOA MaxCut optimizations):

```bash
python run_prr_revision_benchmarks.py
```

---

## Core Module (`qaoa_causal_dst_refined.py`)

For interactive single-slice spectrum checks, integer/rational/commensurate-irrational/incommensurate boundary tests (SM Table S2), and assembled full-gradient exactness tests (SM Table S1):

```python
import qaoa_causal_dst_refined as mod

G = mod.build_random_regular_graph(14, d=3, seed=123, ensure_connected=True)
W = mod.make_integer_weights(G, low=1, high=3, seed=101)

err_gamma = mod.experiment_equivalence_all_layers(
    G, p=3, trials=5, weights=W, dst_mode="auto", param_type="gamma", seed=1234
)
err_beta = mod.experiment_equivalence_all_layers(
    G, p=3, trials=5, weights=W, dst_mode="auto", param_type="beta", seed=1234
)
err_full = mod.experiment_equivalence_full_gradient(
    G, p=3, trials=5, weights=W, dst_mode="auto", seed=1234
)
```

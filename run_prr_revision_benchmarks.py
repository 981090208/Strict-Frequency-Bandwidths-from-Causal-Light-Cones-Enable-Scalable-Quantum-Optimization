#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible benchmark suite for Physical Review Research revision (LR20293W):
"Strict Frequency Bandwidths from Causal Light Cones Enable Scalable Exact
Gradient Evaluation in Quantum Optimization"

Generates:
1. ../figures/figure2.pdf                   -- Cost-angle gradient setting scaling (p=6) vs m
2. ../figures/figure3.pdf                   -- (a) Exactness scatter, (b) Shot-noise RMSE vs M_tot,
                                               (c) Finite-shot QAOA MaxCut optimization vs cumulative settings
3. ../figures/figureS1_full_scaling.pdf     -- Full-gradient (gamma + beta) setting scaling (p=6) vs m
4. figures/figureS2_rmse_panels.pdf         -- Multi-graph shot-noise RMSE comparison (Causal PSR wgt/unif,
                                               Causal DST-I, GPSR (global cutoff), Standard PSR, Stochastic PSR, SPSA)
5. ../figures/figureS3_noisy_opt_detail.pdf -- Detailed finite-shot QAOA optimization (RR14 p=2 & Path14 p=3)
6. prr_revision_benchmark_results.json      -- Complete numerical data log (including Table S3 TFIM & XYZ+TF)

Usage:
  python run_prr_revision_benchmarks.py                   # Run all simulations from scratch and save figures + JSON
  python run_prr_revision_benchmarks.py --replot-from-json # Regenerate all 5 PDFs directly from saved JSON
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
FIG_DIR = (ROOT_DIR / "figures") if (ROOT_DIR / "R-Manuscript.tex").exists() else (CODE_DIR / "figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CODE_DIR))
import qaoa_causal_dst_refined as ref_mod


# =====================================================================
# Global publication-grade Matplotlib style (matching Figure 1 & PRR)
# =====================================================================
def set_prr_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.labelsize": 12.5,
        "axes.titlesize": 12.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 1.15,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# =====================================================================
# Exact shift rules and integer largest-remainder shot allocation
# =====================================================================
def eqpsr_rule(K: int, c_ell: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Equidistant generalized PSR (Causal PSR) nodes and weights on {1, ..., K} rescaled by c_ell."""
    if K <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    k = np.arange(1, K + 1, dtype=np.float64)
    s = (2.0 * k - 1.0) * np.pi / (2.0 * K)
    alpha = ((-1.0) ** (k - 1.0)) / (4.0 * K * (np.sin(0.5 * s) ** 2))
    return c_ell * s, alpha / c_ell


def dst1_rule(K: int, c_ell: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form DST-I nodes and cotangent weights on {1, ..., K} rescaled by c_ell."""
    if K <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    k = np.arange(1, K + 1, dtype=np.float64)
    s = np.pi * k / (K + 1.0)
    alpha = 0.5 * ((-1.0) ** (k - 1.0)) / np.tan(0.5 * np.pi * k / (K + 1.0))
    return c_ell * s, alpha / c_ell


def largest_remainder_shots(weights_nonneg: Sequence[float], total_shots: int) -> np.ndarray:
    """Allocate integer shots >= 1 summing strictly to total_shots via exact constrained
    proportional water-filling (active-set KKT solution) plus Hamilton largest-remainder rounding."""
    w = np.asarray(weights_nonneg, dtype=np.float64)
    L = w.size
    if total_shots < L:
        raise ValueError(f"total_shots={total_shots} must be >= number of settings L={L}.")
    if total_shots == L:
        return np.ones(L, dtype=np.int64)

    fixed = np.zeros(L, dtype=bool)
    alloc_cont = np.empty(L, dtype=np.float64)
    while True:
        rem_shots = int(total_shots) - int(np.sum(fixed))
        w_act_sum = float(np.sum(w[~fixed]))
        if w_act_sum <= 0.0:
            alloc_cont[fixed] = 1.0
            alloc_cont[~fixed] = float(rem_shots) / float(np.sum(~fixed))
            break
        alloc_cont[fixed] = 1.0
        alloc_cont[~fixed] = (w[~fixed] / w_act_sum) * float(rem_shots)
        newly_fixed = (~fixed) & (alloc_cont < 1.0 - 1e-12)
        if not np.any(newly_fixed):
            break
        fixed |= newly_fixed

    alloc = np.maximum(1, np.floor(alloc_cont + 1e-12).astype(np.int64))
    diff = int(total_shots) - int(np.sum(alloc))
    if diff > 0:
        rem = alloc_cont - alloc
        order = np.argsort(-rem, kind="mergesort")
        alloc[order[:diff]] += 1
    assert int(np.sum(alloc)) == int(total_shots)
    assert np.all(alloc >= 1)
    return alloc


# =====================================================================
# Line-graph causal bounds & Wierichs global Laplacian spectral bound
# =====================================================================
def causal_cutoffs_unweighted(G: nx.Graph, p: int) -> Tuple[List[int], List[int]]:
    """
    Return layerwise cutoffs (K_gamma_list, K_beta_eff_list) for l = 1..p:
      - Unweighted MaxCut cost angle: Delta_e = 1, c_l = 1 => K_gamma = max_{e0} |B_{p-l+1}(e0)|
      - Standard X-mixer angle: Delta_v^(B) = 2, even-integer spacing u_l = 2 (c_l = 1/2)
        => K_beta_eff = max_{e0} |V(B_{p-l}(e0))| (2 * K_beta_eff settings per mixer layer).
    """
    incident = ref_mod.build_incident_edge_index(G)
    edges = ref_mod.edges_list(G)
    max_R = p

    max_edge_ball_by_r = [0] * (max_R + 1)
    max_vert_supp_by_r = [0] * (max_R + 1)

    for e0 in edges:
        visited = {e0: 0}
        frontier = [e0]
        balls_by_d: List[List[Tuple[int, int]]] = [[e0]]
        for d in range(1, max_R + 1):
            nxt = []
            for e in frontier:
                u, v = e
                for cand in incident[u] + incident[v]:
                    if cand not in visited:
                        visited[cand] = d
                        nxt.append(cand)
            balls_by_d.append(nxt)
            frontier = nxt
            if not frontier:
                for _ in range(d + 1, max_R + 1):
                    balls_by_d.append([])
                break

        cum_edges = 0
        verts_so_far = set()
        for r in range(max_R + 1):
            cum_edges += len(balls_by_d[r])
            for a, b in balls_by_d[r]:
                verts_so_far.add(a)
                verts_so_far.add(b)
            if cum_edges > max_edge_ball_by_r[r]:
                max_edge_ball_by_r[r] = cum_edges
            if len(verts_so_far) > max_vert_supp_by_r[r]:
                max_vert_supp_by_r[r] = len(verts_so_far)

    K_gamma, K_beta_eff = [], []
    for ell in range(1, p + 1):
        r_ell = p - ell
        K_gamma.append(int(max_edge_ball_by_r[r_ell + 1]))
        K_beta_eff.append(int(max_vert_supp_by_r[r_ell]))
    return K_gamma, K_beta_eff


def wierichs_laplacian_bound(G: nx.Graph) -> int:
    """Mohar-Poljak Laplacian upper bound phi_Lap(G) = min(m, floor(n * lambda_max(L_G) / 4))."""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if nx.is_bipartite(G):
        return int(m)
    L_mat = nx.laplacian_matrix(G).astype(np.float64)
    if n <= 120:
        lam_max = float(np.max(np.linalg.eigvalsh(L_mat.toarray())))
    else:
        lam_max = float(eigsh(L_mat, k=1, which="LA", tol=1e-6, return_eigenvectors=False)[0])
    phi = int(np.floor(0.25 * n * lam_max + 1e-9))
    return max(1, min(int(m), phi))


# =====================================================================
# Batched fast statevector QAOA simulator
# =====================================================================
class FastQAOASimulator:
    """Vectorized & batch-capable statevector QAOA simulator for n <= 18.
    Note: When weights is None, uses unweighted MaxCut generator C = -0.5 * sum_e Z_u Z_v
    and normalized objective F = C_MC / m. When weights is supplied, uses generalized Ising
    generator C = sum_e w_e Z_u Z_v and normalized objective F = <C> / sum_e |w_e|."""

    def __init__(self, G: nx.Graph, weights: Optional[Dict[Tuple[int, int], float]] = None):
        self.G = G
        self.nodes = list(G.nodes())
        self.n = len(self.nodes)
        self.node_to_idx = {v: i for i, v in enumerate(self.nodes)}
        self.raw_edges = list(G.edges())
        self.edges = [tuple(sorted((self.node_to_idx[u], self.node_to_idx[v]))) for u, v in self.raw_edges]
        self.m = len(self.edges)
        self.dim = 1 << self.n

        idx_grid = np.arange(self.dim, dtype=np.int64)
        z_bits = np.empty((self.n, self.dim), dtype=np.float64)
        for q in range(self.n):
            bit = (idx_grid >> (self.n - 1 - q)) & 1
            z_bits[q] = np.where(bit == 0, 1.0, -1.0)
        self.z_bits = z_bits

        self.edge_zz = np.empty((self.m, self.dim), dtype=np.float64)
        for idx_e, (u_raw, v_raw) in enumerate(self.raw_edges):
            u, v = self.node_to_idx[u_raw], self.node_to_idx[v_raw]
            self.edge_zz[idx_e] = z_bits[u] * z_bits[v]

        if weights is None:
            self.is_unweighted_maxcut = True
            self.w_arr = np.full(self.m, -0.5, dtype=np.float64)
            self.c_diag = -0.5 * np.sum(self.edge_zz, axis=0)
            self.cut_int = np.rint(0.5 * (self.m - np.sum(self.edge_zz, axis=0))).astype(np.int64)
            self.f_diag = self.cut_int.astype(np.float64) / float(self.m)
            self.maxcut_val = int(np.max(self.cut_int))
        else:
            self.is_unweighted_maxcut = False
            self.w_arr = np.empty(self.m, dtype=np.float64)
            for idx_e, (u_raw, v_raw) in enumerate(self.raw_edges):
                key = (u_raw, v_raw) if (u_raw, v_raw) in weights else (v_raw, u_raw)
                self.w_arr[idx_e] = float(weights[key])
            self.c_diag = np.sum(self.w_arr[:, None] * self.edge_zz, axis=0)
            self.cut_int = None
            norm_N = float(np.sum(np.abs(self.w_arr)))
            self.f_diag = self.c_diag / norm_N
            self.maxcut_val = None

    def _apply_rx_batch(self, psi_batch: np.ndarray, beta: float) -> np.ndarray:
        B = psi_batch.shape[0]
        c = np.cos(beta)
        s = -1j * np.sin(beta)
        buf = psi_batch.copy()
        nxt = np.empty_like(buf)
        for q in range(self.n):
            v = buf.reshape(B, 1 << q, 2, 1 << (self.n - 1 - q))
            out_v = nxt.reshape(B, 1 << q, 2, 1 << (self.n - 1 - q))
            b0, b1 = v[:, :, 0, :], v[:, :, 1, :]
            out_v[:, :, 0, :] = c * b0 + s * b1
            out_v[:, :, 1, :] = s * b0 + c * b1
            buf, nxt = nxt, buf
        return buf

    def _apply_rx_single_qubit_batch(self, psi_batch: np.ndarray, q: int, delta_beta: float) -> np.ndarray:
        B = psi_batch.shape[0]
        c = np.cos(delta_beta)
        s = -1j * np.sin(delta_beta)
        out = np.empty_like(psi_batch)
        v = psi_batch.reshape(B, 1 << q, 2, 1 << (self.n - 1 - q))
        out_v = out.reshape(B, 1 << q, 2, 1 << (self.n - 1 - q))
        b0, b1 = v[:, :, 0, :], v[:, :, 1, :]
        out_v[:, :, 0, :] = c * b0 + s * b1
        out_v[:, :, 1, :] = s * b0 + c * b1
        return out

    def forward_single(self, gammas: Sequence[float], betas: Sequence[float]) -> np.ndarray:
        psi = np.full((1, self.dim), 1.0 / np.sqrt(self.dim), dtype=np.complex128)
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * float(g) * self.c_diag)[None, :]
            psi = self._apply_rx_batch(psi, float(b))
        return psi[0]

    def shifted_states_layer_gamma(
        self, gammas: Sequence[float], betas: Sequence[float], ell: int, shifts_signed: np.ndarray
    ) -> np.ndarray:
        p = len(gammas)
        psi = np.full((1, self.dim), 1.0 / np.sqrt(self.dim), dtype=np.complex128)
        for k in range(ell):
            psi = psi * np.exp(-1j * float(gammas[k]) * self.c_diag)[None, :]
            psi = self._apply_rx_batch(psi, float(betas[k]))
        g_vals = float(gammas[ell]) + np.asarray(shifts_signed, dtype=np.float64)
        psi_b = psi * np.exp(-1j * g_vals[:, None] * self.c_diag[None, :])
        psi_b = self._apply_rx_batch(psi_b, float(betas[ell]))
        for k in range(ell + 1, p):
            psi_b = psi_b * np.exp(-1j * float(gammas[k]) * self.c_diag)[None, :]
            psi_b = self._apply_rx_batch(psi_b, float(betas[k]))
        return psi_b

    def shifted_probs_layer_gamma(
        self, gammas: Sequence[float], betas: Sequence[float], ell: int, shifts_signed: np.ndarray
    ) -> np.ndarray:
        return np.abs(self.shifted_states_layer_gamma(gammas, betas, ell, shifts_signed)) ** 2

    def shifted_states_layer_beta(
        self, gammas: Sequence[float], betas: Sequence[float], ell: int, shifts_signed: np.ndarray
    ) -> np.ndarray:
        p = len(gammas)
        psi = np.full((1, self.dim), 1.0 / np.sqrt(self.dim), dtype=np.complex128)
        for k in range(ell):
            psi = psi * np.exp(-1j * float(gammas[k]) * self.c_diag)[None, :]
            psi = self._apply_rx_batch(psi, float(betas[k]))
        psi = psi * np.exp(-1j * float(gammas[ell]) * self.c_diag)[None, :]
        psi_base = self._apply_rx_batch(psi, float(betas[ell]))
        psi_b = np.stack([self._apply_rx_batch(psi_base, float(s_val))[0] for s_val in shifts_signed], axis=0)
        for k in range(ell + 1, p):
            psi_b = psi_b * np.exp(-1j * float(gammas[k]) * self.c_diag)[None, :]
            psi_b = self._apply_rx_batch(psi_b, float(betas[k]))
        return psi_b

    def shifted_probs_layer_beta(
        self, gammas: Sequence[float], betas: Sequence[float], ell: int, shifts_signed: np.ndarray
    ) -> np.ndarray:
        return np.abs(self.shifted_states_layer_beta(gammas, betas, ell, shifts_signed)) ** 2

    def gate_psr_states_gamma(
        self, gammas: Sequence[float], betas: Sequence[float], ell: int, selected_edges: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        p = len(gammas)
        psi = np.full((1, self.dim), 1.0 / np.sqrt(self.dim), dtype=np.complex128)
        for k in range(ell):
            psi = psi * np.exp(-1j * float(gammas[k]) * self.c_diag)[None, :]
            psi = self._apply_rx_batch(psi, float(betas[k]))
        psi_cost = psi * np.exp(-1j * float(gammas[ell]) * self.c_diag)[None, :]
        e_zz = self.edge_zz if selected_edges is None else self.edge_zz[np.asarray(selected_edges, dtype=np.int64)]
        n_e = e_zz.shape[0]
        phases_plus = np.exp(+1j * (np.pi / 4.0) * e_zz)
        phases_minus = np.exp(-1j * (np.pi / 4.0) * e_zz)
        interleaved = np.empty((2 * n_e, self.dim), dtype=np.complex128)
        interleaved[0::2] = psi_cost * phases_plus
        interleaved[1::2] = psi_cost * phases_minus
        psi_b = self._apply_rx_batch(interleaved, float(betas[ell]))
        for k in range(ell + 1, p):
            psi_b = psi_b * np.exp(-1j * float(gammas[k]) * self.c_diag)[None, :]
            psi_b = self._apply_rx_batch(psi_b, float(betas[k]))
        return psi_b

    def gate_psr_probs_gamma(
        self, gammas: Sequence[float], betas: Sequence[float], ell: int, selected_edges: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        return np.abs(self.gate_psr_states_gamma(gammas, betas, ell, selected_edges=selected_edges)) ** 2

    def gate_psr_states_beta(
        self, gammas: Sequence[float], betas: Sequence[float], ell: int, selected_qubits: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        p = len(gammas)
        psi = np.full((1, self.dim), 1.0 / np.sqrt(self.dim), dtype=np.complex128)
        for k in range(ell):
            psi = psi * np.exp(-1j * float(gammas[k]) * self.c_diag)[None, :]
            psi = self._apply_rx_batch(psi, float(betas[k]))
        psi = psi * np.exp(-1j * float(gammas[ell]) * self.c_diag)[None, :]
        psi_base = self._apply_rx_batch(psi, float(betas[ell]))
        q_list = range(self.n) if selected_qubits is None else list(selected_qubits)
        interleaved = np.empty((2 * len(q_list), self.dim), dtype=np.complex128)
        for idx_q, q in enumerate(q_list):
            interleaved[2 * idx_q : 2 * idx_q + 1] = self._apply_rx_single_qubit_batch(psi_base, int(q), +np.pi / 4.0)
            interleaved[2 * idx_q + 1 : 2 * idx_q + 2] = self._apply_rx_single_qubit_batch(psi_base, int(q), -np.pi / 4.0)
        psi_b = interleaved
        for k in range(ell + 1, p):
            psi_b = psi_b * np.exp(-1j * float(gammas[k]) * self.c_diag)[None, :]
            psi_b = self._apply_rx_batch(psi_b, float(betas[k]))
        return psi_b

    def gate_psr_probs_beta(
        self, gammas: Sequence[float], betas: Sequence[float], ell: int, selected_qubits: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        return np.abs(self.gate_psr_states_beta(gammas, betas, ell, selected_qubits=selected_qubits)) ** 2

    def sample_maxcut_F_batch(
        self, probs_batch: np.ndarray, shots_per_row: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        assert self.is_unweighted_maxcut
        B = probs_batch.shape[0]
        out = np.empty(B, dtype=np.float64)
        cut_levels = np.arange(self.m + 1, dtype=np.float64) / float(self.m)
        for b in range(B):
            p_cut = np.bincount(self.cut_int, weights=probs_batch[b], minlength=self.m + 1)
            p_cut = np.maximum(0.0, p_cut)
            p_cut /= np.sum(p_cut)
            M_b = int(shots_per_row[b])
            counts = rng.multinomial(M_b, p_cut)
            out[b] = float(np.dot(counts, cut_levels)) / float(M_b)
        return out


# =====================================================================
# Experiment 1: Scaling of Circuit Settings (Fig. 2 & Fig. S1)
# =====================================================================
def draw_topology_icon(ax, family: str) -> None:
    ins = ax.inset_axes([0.07, 0.72, 0.20, 0.22])
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_linewidth(0.8)
        sp.set_edgecolor("#555555")
    ins.set_facecolor("white")

    if family == "1D Chain":
        xs, ys = [0.15, 0.5, 0.85], [0.5, 0.5, 0.5]
        ins.plot(xs, ys, "-", color="#222222", lw=1.2, zorder=1)
        ins.scatter(xs, ys, s=22, facecolors="white", edgecolors="#222222", linewidths=1.2, zorder=2)
    elif family == "2D Grid":
        pts = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]:
            ins.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], "-", color="#222222", lw=1.2, zorder=1)
        ins.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, facecolors="white", edgecolors="#222222", linewidths=1.2, zorder=2)
    else:
        pts6 = [(0.20, 0.75), (0.20, 0.25), (0.50, 0.62), (0.50, 0.38), (0.80, 0.75), (0.80, 0.25)]
        for i, j in [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 4), (3, 5), (4, 5)]:
            ins.plot([pts6[i][0], pts6[j][0]], [pts6[i][1], pts6[j][1]], "-", color="#222222", lw=1.0, zorder=1)
        ins.scatter([p[0] for p in pts6], [p[1] for p in pts6], s=18, facecolors="white", edgecolors="#222222", linewidths=1.1, zorder=2)
    ins.set_xlim(0, 1)
    ins.set_ylim(0, 1)


def run_scaling_benchmarks(p: int = 6, seed: int = 1234) -> Dict[str, object]:
    print("\n[1/5] Running circuit-setting scaling benchmarks (p=6)...")
    rng = np.random.default_rng(seed)
    n_list_chain = [25, 45, 85, 160, 320, 640, 1280, 2500, 5000, 10000]
    side_list_grid = [4, 6, 8, 11, 16, 22, 32, 45, 64, 85]
    n_list_rr = [20, 36, 68, 130, 250, 500, 1000, 2000, 4000, 8000]
    rr_trials = 8

    data: Dict[str, Dict[str, List[float]]] = {}
    for fam in ["1D Chain", "2D Grid", "Random 3-regular"]:
        data[fam] = {
            "m": [], "n": [], "gamma_gate_psr": [], "gamma_wierichs_lap": [],
            "gamma_global_floor": [], "gamma_causal": [],
            "full_gate_psr": [], "full_wierichs_lap": [], "full_causal": [],
        }

    for n in n_list_chain:
        G = nx.path_graph(n)
        m = G.number_of_edges()
        kg, kb = causal_cutoffs_unweighted(G, p)
        phi = wierichs_laplacian_bound(G)
        d = data["1D Chain"]
        d["m"].append(float(m)); d["n"].append(float(n))
        d["gamma_gate_psr"].append(float(2 * p * m))
        d["gamma_wierichs_lap"].append(float(2 * p * phi))
        d["gamma_global_floor"].append(float(p * m))
        d["gamma_causal"].append(float(2 * sum(kg)))
        d["full_gate_psr"].append(float(2 * p * (m + n)))
        d["full_wierichs_lap"].append(float(2 * p * (phi + n)))
        d["full_causal"].append(float(2 * (sum(kg) + sum(kb))))

    for side in side_list_grid:
        G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(side, side))
        n, m = G.number_of_nodes(), G.number_of_edges()
        kg, kb = causal_cutoffs_unweighted(G, p)
        phi = wierichs_laplacian_bound(G)
        d = data["2D Grid"]
        d["m"].append(float(m)); d["n"].append(float(n))
        d["gamma_gate_psr"].append(float(2 * p * m))
        d["gamma_wierichs_lap"].append(float(2 * p * phi))
        d["gamma_global_floor"].append(float(p * m))
        d["gamma_causal"].append(float(2 * sum(kg)))
        d["full_gate_psr"].append(float(2 * p * (m + n)))
        d["full_wierichs_lap"].append(float(2 * p * (phi + n)))
        d["full_causal"].append(float(2 * (sum(kg) + sum(kb))))

    for n in n_list_rr:
        n_even = n if (3 * n) % 2 == 0 else n + 1
        acc = {k: [] for k in data["Random 3-regular"].keys()}
        valid = 0
        while valid < rr_trials:
            s_try = int(rng.integers(0, 10**9))
            G = nx.random_regular_graph(3, n_even, seed=s_try)
            if not nx.is_connected(G):
                continue
            m = G.number_of_edges()
            kg, kb = causal_cutoffs_unweighted(G, p)
            phi = wierichs_laplacian_bound(G)
            acc["m"].append(m); acc["n"].append(n_even)
            acc["gamma_gate_psr"].append(2 * p * m)
            acc["gamma_wierichs_lap"].append(2 * p * phi)
            acc["gamma_global_floor"].append(p * m)
            acc["gamma_causal"].append(2 * sum(kg))
            acc["full_gate_psr"].append(2 * p * (m + n_even))
            acc["full_wierichs_lap"].append(2 * p * (phi + n_even))
            acc["full_causal"].append(2 * (sum(kg) + sum(kb)))
            valid += 1
        for k in acc:
            data["Random 3-regular"][k].append(float(np.mean(acc[k])))

    return data


def plot_scaling_figures(scaling_data: Dict[str, object]) -> None:
    set_prr_style()
    families = ["1D Chain", "2D Grid", "Random 3-regular"]
    panel_titles = ["(a) 1D Chain", "(b) 2D Grid", "(c) Random 3-regular"]

    # Main Text Figure 2
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.65), sharey=True)
    for idx, (ax, fam, ptitle) in enumerate(zip(axes, families, panel_titles)):
        d = scaling_data[fam]
        m_arr = np.array(d["m"], dtype=float)
        ax.loglog(m_arr, d["gamma_gate_psr"], "-", color="#1f5aa6", lw=2.0, label="Standard PSR", zorder=3)
        ax.loglog(
            m_arr, d["gamma_wierichs_lap"], "^--", color="#2ca02c", lw=1.4, ms=5.7,
            dashes=(4.2, 2.6), markerfacecolor="white", markeredgewidth=1.3,
            label="GPSR (global cutoff)", zorder=4
        )
        ax.loglog(
            m_arr, d["gamma_global_floor"], "-.", color="#2b2b2b", lw=1.45,
            dashes=(5.0, 2.0, 1.2, 2.0), label="GPSR (global-cutoff lower bound)", zorder=2
        )
        ax.loglog(
            m_arr, d["gamma_causal"], "s-", color="#d95f02", lw=1.8, ms=5.4,
            markerfacecolor="white", markeredgewidth=1.4, label="Causal PSR", zorder=5
        )
        ax.set_title(ptitle, pad=7)
        if idx == 1:
            ax.set_xlabel(r"Number of edges $m$")
            ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=8.2)
        if idx == 0:
            ax.set_ylabel(r"Circuit settings $N_{\mathrm{settings}}$")
        ax.set_ylim(32, 4.5e5)
        ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
        ax.grid(True, which="major", ls=":", alpha=0.28)
        draw_topology_icon(ax, fam)
    fig.subplots_adjust(wspace=0.07, left=0.07, right=0.99, bottom=0.17, top=0.89)
    fig.savefig(FIG_DIR / "figure2.pdf")
    plt.close(fig)

    # Supplemental Material Figure S1
    fig_s1, axes_s1 = plt.subplots(1, 3, figsize=(13.2, 3.65), sharey=True)
    for idx, (ax, fam, ptitle) in enumerate(zip(axes_s1, families, panel_titles)):
        d = scaling_data[fam]
        m_arr = np.array(d["m"], dtype=float)
        n_arr = np.array(d["n"], dtype=float)
        y_floor = 6.0 * (m_arr + 2.0 * n_arr)
        ax.loglog(m_arr, d["full_gate_psr"], "-", color="#1f5aa6", lw=2.0, label="Standard PSR", zorder=3)
        ax.loglog(
            m_arr, d["full_wierichs_lap"], "^--", color="#2ca02c", lw=1.4, ms=5.7,
            dashes=(4.2, 2.6), markerfacecolor="white", markeredgewidth=1.3,
            label="GPSR (global cutoff)", zorder=4
        )
        ax.loglog(
            m_arr, y_floor, "-.", color="#2b2b2b", lw=1.45,
            dashes=(5.0, 2.0, 1.2, 2.0), label="GPSR (global-cutoff lower bound)", zorder=2
        )
        ax.loglog(
            m_arr, d["full_causal"], "s-", color="#d95f02", lw=1.8, ms=5.4,
            markerfacecolor="white", markeredgewidth=1.4, label="Causal PSR", zorder=5
        )
        ax.set_title(ptitle, pad=7)
        if idx == 1:
            ax.set_xlabel(r"Number of edges $m$")
            ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=8.2)
        if idx == 0:
            ax.set_ylabel(r"Full-gradient settings $N_{\mathrm{settings}}^{(\gamma,\beta)}$")
        ax.set_ylim(70, 8.0e5)
        ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
        ax.grid(True, which="major", ls=":", alpha=0.28)
        draw_topology_icon(ax, fam)
    fig_s1.subplots_adjust(wspace=0.07, left=0.07, right=0.99, bottom=0.17, top=0.89)
    fig_s1.savefig(FIG_DIR / "figureS1_full_scaling.pdf")
    plt.close(fig_s1)


# =====================================================================
# Experiment 2: Exactness Scatter & Noncommuting Objectives (Table S3)
# =====================================================================
def run_exactness_scatter_data(seed: int = 1234, trials: int = 40) -> Dict[str, object]:
    print("\n[2/5] Running machine-precision exactness validation (n=14, p=3, ell=2)...")
    G = nx.random_regular_graph(3, 14, seed=42)
    weights = ref_mod.make_integer_weights(G, low=1, high=3, seed=seed + 77)
    sim = FastQAOASimulator(G, weights=weights)

    p, ell_idx = 3, 1
    info = ref_mod.bandwidth_bound(G, p, ell_idx, param_type="gamma", weights=weights)
    rule_dst = ref_mod.dst_rule_from_bandinfo(info, dst_mode="auto", exact=True)
    K_modes = int(rule_dst["K_modes"])
    c_ell = 1.0 / float(rule_dst["lattice_step"])

    s_eq, a_eq = eqpsr_rule(K_modes, c_ell=c_ell)
    s_dst, a_dst = dst1_rule(K_modes, c_ell=c_ell)

    rng = np.random.default_rng(seed)
    psr_vals, eq_vals, dst_vals = [], [], []
    for _ in range(trials):
        gammas = rng.uniform(-np.pi, np.pi, size=p).tolist()
        betas = rng.uniform(-np.pi, np.pi, size=p).tolist()
        g_psr = ref_mod.grad_psr_gatelevel(G, p, ell_idx, gammas, betas, weights=weights)
        f_eq = sim.shifted_probs_layer_gamma(gammas, betas, ell_idx, np.concatenate([s_eq, -s_eq])) @ sim.f_diag
        g_eq = float(np.dot(a_eq, f_eq[:K_modes] - f_eq[K_modes:]))
        f_dst = sim.shifted_probs_layer_gamma(gammas, betas, ell_idx, np.concatenate([s_dst, -s_dst])) @ sim.f_diag
        g_dst = float(np.dot(a_dst, f_dst[:K_modes] - f_dst[K_modes:]))
        psr_vals.append(g_psr); eq_vals.append(g_eq); dst_vals.append(g_dst)

    psr_arr, eq_arr, dst_arr = np.array(psr_vals), np.array(eq_vals), np.array(dst_vals)
    return {
        "K_modes": K_modes, "N_settings": 2 * K_modes,
        "psr": psr_arr.tolist(), "eqpsr": eq_arr.tolist(), "dst1": dst_arr.tolist(),
        "max_err_eqpsr": float(np.max(np.abs(eq_arr - psr_arr))),
        "max_err_dst1": float(np.max(np.abs(dst_arr - psr_arr))),
    }


def _apply_hadamard_all(psi_batch: np.ndarray, n: int) -> np.ndarray:
    B = psi_batch.shape[0]
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    buf = psi_batch.copy()
    nxt = np.empty_like(buf)
    for q in range(n):
        v = buf.reshape(B, 1 << q, 2, 1 << (n - 1 - q))
        out_v = nxt.reshape(B, 1 << q, 2, 1 << (n - 1 - q))
        b0, b1 = v[:, :, 0, :], v[:, :, 1, :]
        out_v[:, :, 0, :] = inv_sqrt2 * (b0 + b1)
        out_v[:, :, 1, :] = inv_sqrt2 * (b0 - b1)
        buf, nxt = nxt, buf
    return buf


def _apply_hsdag_all(psi_batch: np.ndarray, n: int) -> np.ndarray:
    B = psi_batch.shape[0]
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    buf = psi_batch.copy()
    nxt = np.empty_like(buf)
    for q in range(n):
        v = buf.reshape(B, 1 << q, 2, 1 << (n - 1 - q))
        out_v = nxt.reshape(B, 1 << q, 2, 1 << (n - 1 - q))
        b0, b1 = v[:, :, 0, :], -1j * v[:, :, 1, :]
        out_v[:, :, 0, :] = inv_sqrt2 * (b0 + b1)
        out_v[:, :, 1, :] = inv_sqrt2 * (b0 - b1)
        buf, nxt = nxt, buf
    return buf


def _s1_trial_worker(args):
    gs, bs = args
    G = ref_mod.build_random_regular_graph(14, d=3, seed=123, ensure_connected=True)
    W = ref_mod.make_integer_weights(G, low=1, high=3, seed=101)
    gr = ref_mod.precompute_dst_rules_all_layers(G, 3, weights=W, dst_mode="auto", exact=True, param_type="gamma")
    br = ref_mod.precompute_dst_rules_all_layers(G, 3, weights=W, dst_mode="auto", exact=True, param_type="beta")
    gp_g, gp_b, _ = ref_mod.grad_psr_full(G, 3, gs, bs, weights=W)
    gd_g, gd_b, _, _ = ref_mod.grad_dst_full(G, 3, gs, bs, weights=W, gamma_rules=gr, beta_rules=br)
    ge_g, ge_b = [], []
    for ell in range(3):
        Kg = gr[ell]["K_modes"]
        sg, ag = eqpsr_rule(Kg, c_ell=1.0 / float(gr[ell]["info"]["lattice_step"]))
        ge_g.append(sum(
            ak * (ref_mod.parameter_slice(G, 3, ell, gs[ell] + sk, gs, bs, param_type="gamma", weights=W)
                  - ref_mod.parameter_slice(G, 3, ell, gs[ell] - sk, gs, bs, param_type="gamma", weights=W))
            for ak, sk in zip(ag, sg)
        ))
        Kb = br[ell]["K_modes"]
        sb, ab = eqpsr_rule(Kb, c_ell=1.0 / float(br[ell]["info"]["lattice_step"]))
        ge_b.append(sum(
            ak * (ref_mod.parameter_slice(G, 3, ell, bs[ell] + sk, gs, bs, param_type="beta", weights=W)
                  - ref_mod.parameter_slice(G, 3, ell, bs[ell] - sk, gs, bs, param_type="beta", weights=W))
            for ak, sk in zip(ab, sb)
        ))
    return (
        float(np.max(np.abs(gp_g - np.array(ge_g)))),
        float(np.max(np.abs(gp_b - np.array(ge_b)))),
        float(np.max(np.abs(gp_g - gd_g))),
        float(np.max(np.abs(gp_b - gd_b))),
    )


def run_sm_tables_s1_s2() -> Tuple[Dict[str, object], Dict[str, object]]:
    """Compute dual-column (Causal PSR vs. Causal DST-I) results for SM Tables S1 and S2."""
    print("\n[2b/5] Running SM Table S1 (integrated full gradient) and Table S2 (spectral boundaries)...")
    rng = np.random.default_rng(1234)
    s1_tasks = [([float(rng.uniform(-1.0, 1.0)) for _ in range(3)], [float(rng.uniform(-1.0, 1.0)) for _ in range(3)]) for _ in range(5)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as ex:
        s1_rows = list(ex.map(_s1_trial_worker, s1_tasks))
    eq_g = max(r[0] for r in s1_rows)
    eq_b = max(r[1] for r in s1_rows)
    dst_g = max(r[2] for r in s1_rows)
    dst_b = max(r[3] for r in s1_rows)
    table_s1 = {
        "causal_psr": {"cost_angles": eq_g, "mixer_angles": eq_b, "full_gradient": max(eq_g, eq_b)},
        "causal_dst1": {"cost_angles": dst_g, "mixer_angles": dst_b, "full_gradient": max(dst_g, dst_b)},
    }

    G_p8 = ref_mod.build_path_graph(8)
    table_s2: Dict[str, Dict[str, Dict[str, float]]] = {"gamma": {}, "beta": {}}
    for param_type, base_seed in [("gamma", 1234), ("beta", 2234)]:
        cases = {
            "integer": (ref_mod.make_integer_weights(G_p8, low=1, high=3, seed=base_seed + 11), None),
            "rational": (ref_mod.make_demo_rational_weights(G_p8), None),
            "commensurate_irrational": (
                ref_mod.make_commensurate_irrational_weights(G_p8),
                2.0 * float(np.sqrt(2.0)) if param_type == "gamma" else None,
            ),
            "incommensurate": (ref_mod.make_incommensurate_weights(G_p8), None),
        }
        for idx, (label, (w_case, kls)) in enumerate(cases.items()):
            info = ref_mod.bandwidth_bound(G_p8, 3, 1, param_type=param_type, weights=w_case)
            is_exact = not (param_type == "gamma" and label == "incommensurate")
            rule = ref_mod.dst_rule_from_bandinfo(info, dst_mode="auto", exact=is_exact, known_lattice_step=kls)
            K = int(rule["K_modes"])
            c_ell = 1.0 / float(rule["lattice_step"])
            s_eq, a_eq = eqpsr_rule(K, c_ell=c_ell)
            s_case = base_seed + 101 * idx
            err_eq, err_dst = 0.0, 0.0
            for t_idx in range(40):
                gs, bs = ref_mod.sample_random_qaoa_angles(3, seed=s_case + 7919 * t_idx, low=-0.8, high=0.8)
                g_psr = ref_mod.grad_psr_layer(G_p8, 3, 1, gs, bs, param_type=param_type, weights=w_case)
                g_dst, _ = ref_mod.grad_dst_layer(
                    G_p8, 3, 1, gs, bs, weights=w_case, dst_mode="auto", exact=is_exact,
                    param_type=param_type, known_lattice_step=kls,
                )
                x0 = float(gs[1]) if param_type == "gamma" else float(bs[1])
                g_eq = sum(
                    ak * (ref_mod.parameter_slice(G_p8, 3, 1, x0 + sk, gs, bs, param_type=param_type, weights=w_case)
                          - ref_mod.parameter_slice(G_p8, 3, 1, x0 - sk, gs, bs, param_type=param_type, weights=w_case))
                    for ak, sk in zip(a_eq, s_eq)
                )
                err_eq = max(err_eq, float(abs(g_psr - g_eq)))
                err_dst = max(err_dst, float(abs(g_psr - g_dst)))
            table_s2[param_type][label] = {"causal_psr": err_eq, "causal_dst1": err_dst}
    return table_s1, table_s2


def _noncomm_trial_worker(args):
    gammas, betas = args
    G = nx.random_regular_graph(3, 14, seed=42)
    p = 3
    sim = FastQAOASimulator(G, weights=None)
    K_gamma, K_beta_eff = causal_cutoffs_unweighted(G, p)
    rng_coup = np.random.default_rng(202611)
    Jz_tfim = rng_coup.uniform(0.5, 1.5, size=sim.m)
    hx_tfim = rng_coup.uniform(0.5, 1.5, size=sim.n)
    tfim_spec = {
        "diag_z": Jz_tfim @ sim.edge_zz,
        "diag_x": hx_tfim @ sim.z_bits,
        "diag_y": None,
        "norm_N": float(np.sum(np.abs(Jz_tfim)) + np.sum(np.abs(hx_tfim))),
    }
    Jx = rng_coup.uniform(0.5, 1.5, size=sim.m)
    Jy = rng_coup.uniform(0.5, 1.5, size=sim.m)
    Jz = rng_coup.uniform(0.5, 1.5, size=sim.m)
    hx = rng_coup.uniform(0.5, 1.5, size=sim.n)
    xyz_spec = {
        "diag_z": Jz @ sim.edge_zz,
        "diag_x": (Jx @ sim.edge_zz) + (hx @ sim.z_bits),
        "diag_y": Jy @ sim.edge_zz,
        "norm_N": float(np.sum(np.abs(Jx)) + np.sum(np.abs(Jy)) + np.sum(np.abs(Jz)) + np.sum(np.abs(hx))),
    }

    def eval_obj(psi_batch: np.ndarray, spec: dict) -> np.ndarray:
        val = (np.abs(psi_batch) ** 2) @ spec["diag_z"]
        val = val + (np.abs(_apply_hadamard_all(psi_batch, sim.n)) ** 2) @ spec["diag_x"]
        if spec["diag_y"] is not None:
            val = val + (np.abs(_apply_hsdag_all(psi_batch, sim.n)) ** 2) @ spec["diag_y"]
        return val / spec["norm_N"]

    res_trial = {}
    for ell in range(p):
        Kg, Kb = K_gamma[ell], K_beta_eff[ell]
        sg, ag = eqpsr_rule(Kg, c_ell=1.0)
        sb, ab = eqpsr_rule(Kb, c_ell=0.5)
        st_gate_g = sim.gate_psr_states_gamma(gammas, betas, ell)
        st_c_g = sim.shifted_states_layer_gamma(gammas, betas, ell, np.concatenate([sg, -sg]))
        st_gate_b = sim.gate_psr_states_beta(gammas, betas, ell)
        st_c_b = sim.shifted_states_layer_beta(gammas, betas, ell, np.concatenate([sb, -sb]))
        for name, spec in [("TFIM", tfim_spec), ("XYZ_TF", xyz_spec)]:
            vg_gate = eval_obj(st_gate_g, spec)
            g_ref = float(0.5 * np.sum(vg_gate[0::2] - vg_gate[1::2]))
            vg_c = eval_obj(st_c_g, spec)
            g_c = float(np.dot(ag, vg_c[:Kg] - vg_c[Kg:]))

            vb_gate = eval_obj(st_gate_b, spec)
            b_ref = float(np.sum(vb_gate[0::2] - vb_gate[1::2]))
            vb_c = eval_obj(st_c_b, spec)
            b_c = float(np.dot(ab, vb_c[:Kb] - vb_c[Kb:]))
            res_trial[(name, ell)] = (abs(g_ref - g_c), abs(b_ref - b_c))
    return res_trial


def run_noncommuting_objective_benchmarks(trials: int = 40) -> Dict[str, object]:
    """Verify Proposition S9 (SM Table S3): exact causal PSR on TFIM and XYZ+TF with
    continuously sampled real couplings in [0.5, 1.5] on the unweighted commuting QAOA ansatz."""
    print("\n[3/5] Running noncommuting objective exactness benchmarks (TFIM & XYZ+TF, n=14, p=3)...")
    G = nx.random_regular_graph(3, 14, seed=42)
    assert nx.is_connected(G)
    p = 3
    K_gamma, K_beta_eff = causal_cutoffs_unweighted(G, p)
    rng_params = np.random.default_rng(98765)
    param_list = [(rng_params.uniform(-0.9, 0.9, size=p), rng_params.uniform(-0.9, 0.9, size=p)) for _ in range(trials)]

    n_workers = min(14, max(1, (os.cpu_count() or 4) // 2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        trial_dicts = list(ex.map(_noncomm_trial_worker, param_list))

    out: Dict[str, object] = {"K_gamma": K_gamma, "K_beta_eff": K_beta_eff, "models": {}}
    for name in ["TFIM", "XYZ_TF"]:
        max_err_g = [max(td[(name, ell)][0] for td in trial_dicts) for ell in range(p)]
        max_err_b = [max(td[(name, ell)][1] for td in trial_dicts) for ell in range(p)]
        out["models"][name] = {
            "max_err_gamma_by_layer": max_err_g,
            "max_err_beta_by_layer": max_err_b,
            "max_err_full": max(max(max_err_g), max(max_err_b)),
        }
    return out


# =====================================================================
# Experiment 3: Shot-Noise RMSE Suite (including Stochastic PSR & SPSA)
# =====================================================================
def eval_slice_rmse_suite(
    G: nx.Graph,
    p: int,
    ell_1idx: int,
    gammas: Sequence[float],
    betas: Sequence[float],
    K_local: int,
    phi_wierichs: int,
    budgets: Sequence[int] = (400, 1000, 2000, 5000, 10000, 20000, 50000),
    repeats: int = 400,
    seed: int = 202611,
    spsa_seed_base: int = 77000,
    spsr_seed_base: int = 88000,
    c_spsa: float = 0.10,
) -> Dict[str, object]:
    """Evaluate projective multinomial RMSE vs M_tot across unbiased shift rules,
    without-replacement Stochastic PSR, and without-replacement 32-pair SPSA."""
    sim = FastQAOASimulator(G)
    ell_idx = ell_1idx - 1
    m = sim.m
    cut_levels = np.arange(m + 1, dtype=np.float64) / float(m)

    s_exact, a_exact = eqpsr_rule(K_local, c_ell=1.0)
    probs_ex = sim.shifted_probs_layer_gamma(gammas, betas, ell_idx, np.concatenate([s_exact, -s_exact]))
    f_ex = probs_ex @ sim.f_diag
    g_true = float(np.dot(a_exact, f_ex[:K_local] - f_ex[K_local:]))

    schemes = {}

    def _register_shift_rule(name: str, K: int, rule_fn, weighted: bool):
        s_arr, a_arr = rule_fn(K, c_ell=1.0)
        probs = sim.shifted_probs_layer_gamma(gammas, betas, ell_idx, np.concatenate([s_arr, -s_arr]))
        probs_inter = np.empty((2 * K, sim.dim), dtype=np.float64)
        probs_inter[0::2], probs_inter[1::2] = probs[:K], probs[K:]
        coeff_inter = np.empty(2 * K, dtype=np.float64)
        coeff_inter[0::2], coeff_inter[1::2] = +a_arr, -a_arr
        alloc_w = np.abs(coeff_inter) if weighted else np.ones(2 * K, dtype=np.float64)
        schemes[name] = {
            "probs": probs_inter, "coeffs": coeff_inter, "alloc_w": alloc_w,
            "n_settings": 2 * K, "exact_mean": float(coeff_inter @ (probs_inter @ sim.f_diag)),
        }

    _register_shift_rule("causal_eqpsr_wgt", K_local, eqpsr_rule, weighted=True)
    _register_shift_rule("causal_eqpsr_unif", K_local, eqpsr_rule, weighted=False)
    _register_shift_rule("causal_dst1_wgt", K_local, dst1_rule, weighted=True)
    _register_shift_rule("causal_dst1_unif", K_local, dst1_rule, weighted=False)
    _register_shift_rule("wierichs_eqpsr_wgt", phi_wierichs, eqpsr_rule, weighted=True)

    probs_gate = sim.gate_psr_probs_gamma(gammas, betas, ell_idx)
    coeff_gate = np.tile(np.array([0.5, -0.5], dtype=np.float64), m)
    schemes["gate_psr"] = {
        "probs": probs_gate, "coeffs": coeff_gate, "alloc_w": np.ones(2 * m, dtype=np.float64),
        "n_settings": 2 * m, "exact_mean": float(coeff_gate @ (probs_gate @ sim.f_diag)),
    }

    RMSE_SCHEME_SEED_ID = {
        "causal_eqpsr_wgt": 0,
        "causal_eqpsr_unif": 1,
        "causal_dst1_wgt": 2,
        "causal_dst1_unif": 3,
        "wierichs_eqpsr_wgt": 4,
        "gate_psr": 5,
    }

    out_curves: Dict[str, Dict[str, List[float]]] = {}
    for name, sc in schemes.items():
        seed_id = RMSE_SCHEME_SEED_ID[name]
        probs_mat = sc["probs"]
        coeffs = sc["coeffs"]
        B_rows = probs_mat.shape[0]
        row_mu = probs_mat @ sim.f_diag
        row_var = np.empty(B_rows, dtype=np.float64)
        p_cut_rows = np.empty((B_rows, m + 1), dtype=np.float64)
        for b in range(B_rows):
            row_var[b] = float(np.sum(probs_mat[b] * ((sim.f_diag - row_mu[b]) ** 2)))
            pc = np.maximum(0.0, np.bincount(sim.cut_int, weights=probs_mat[b], minlength=m + 1))
            p_cut_rows[b] = pc / np.sum(pc)

        rmse_emp_list, rmse_theo_list = [], []
        for idx_b, M_tot in enumerate(budgets):
            alloc = largest_remainder_shots(sc["alloc_w"], int(M_tot))
            var_theo = float(np.sum((coeffs ** 2) * (row_var / alloc)))
            rng = np.random.default_rng(seed + 1009 * seed_id + 37 * idx_b)
            ests = np.zeros(repeats, dtype=np.float64)
            for b in range(B_rows):
                counts_rep = rng.multinomial(int(alloc[b]), p_cut_rows[b], size=repeats)
                ests += coeffs[b] * ((counts_rep @ cut_levels) / float(alloc[b]))
            rmse_emp_list.append(float(np.sqrt(np.mean((ests - g_true) ** 2))))
            rmse_theo_list.append(float(np.sqrt(var_theo)))

        out_curves[name] = {
            "n_settings": int(sc["n_settings"]), "budgets": [int(x) for x in budgets],
            "rmse_empirical": rmse_emp_list, "rmse_theoretical": rmse_theo_list,
        }

    # Without-replacement Stochastic PSR (q = K_local edges out of m, 2*K_local settings)
    p_cut_gate_p = np.empty((m, m + 1), dtype=np.float64)
    p_cut_gate_m = np.empty((m, m + 1), dtype=np.float64)
    for e_idx in range(m):
        pcp = np.maximum(0.0, np.bincount(sim.cut_int, weights=probs_gate[2 * e_idx], minlength=m + 1))
        pcm = np.maximum(0.0, np.bincount(sim.cut_int, weights=probs_gate[2 * e_idx + 1], minlength=m + 1))
        p_cut_gate_p[e_idx], p_cut_gate_m[e_idx] = pcp / np.sum(pcp), pcm / np.sum(pcm)

    spsr_emp = []
    for idx_b, M_tot in enumerate(budgets):
        rng = np.random.default_rng(spsr_seed_base + 199 * idx_b + 17 * K_local)
        alloc_2k = largest_remainder_shots(np.ones(2 * K_local), int(M_tot))
        errs = np.empty(repeats)
        for r in range(repeats):
            e_idxs = rng.choice(m, size=K_local, replace=False)
            acc = 0.0
            for b_i in range(K_local):
                ei = e_idxs[b_i]
                np_s, nm_s = int(alloc_2k[2 * b_i]), int(alloc_2k[2 * b_i + 1])
                fp = (rng.multinomial(np_s, p_cut_gate_p[ei]) @ cut_levels) / float(np_s)
                fm = (rng.multinomial(nm_s, p_cut_gate_m[ei]) @ cut_levels) / float(nm_s)
                acc += 0.5 * (fp - fm)
            errs[r] = (acc * (float(m) / float(K_local)) - g_true) ** 2
        spsr_emp.append(float(np.sqrt(np.mean(errs))))
    out_curves["stochastic_psr"] = {
        "n_settings": 2 * K_local, "budgets": [int(x) for x in budgets], "rmse_empirical": spsr_emp,
    }

    # Without-replacement 32-pair SPSA (K_local canonical Rademacher pairs fixing Delta_ell = +1)
    theta3 = np.array(list(gammas) + list(betas), dtype=np.float64)
    deltas = []
    for r_tup in itertools.product([-1.0, 1.0], repeat=2 * p - 1):
        lst = list(r_tup)
        lst.insert(ell_idx, 1.0)
        deltas.append(lst)
    deltas = np.array(deltas, dtype=np.float64)
    n_canon = deltas.shape[0]
    p_cut_spsa_p = np.empty((n_canon, m + 1), dtype=np.float64)
    p_cut_spsa_m = np.empty((n_canon, m + 1), dtype=np.float64)
    for idx_d, d in enumerate(deltas):
        tp, tm = theta3 + c_spsa * d, theta3 - c_spsa * d
        pp = np.abs(sim.forward_single(tp[:p], tp[p:])) ** 2
        pm = np.abs(sim.forward_single(tm[:p], tm[p:])) ** 2
        pcp = np.maximum(0.0, np.bincount(sim.cut_int, weights=pp, minlength=m + 1))
        pcm = np.maximum(0.0, np.bincount(sim.cut_int, weights=pm, minlength=m + 1))
        p_cut_spsa_p[idx_d], p_cut_spsa_m[idx_d] = pcp / np.sum(pcp), pcm / np.sum(pcm)

    spsa_emp = []
    for idx_b, M_tot in enumerate(budgets):
        rng = np.random.default_rng(spsa_seed_base + 131 * idx_b)
        alloc_2k = largest_remainder_shots(np.ones(2 * K_local), int(M_tot))
        errs = np.empty(repeats)
        for r in range(repeats):
            d_idxs = rng.choice(n_canon, size=K_local, replace=False)
            acc = 0.0
            for b_i in range(K_local):
                di = d_idxs[b_i]
                np_s, nm_s = int(alloc_2k[2 * b_i]), int(alloc_2k[2 * b_i + 1])
                fp = (rng.multinomial(np_s, p_cut_spsa_p[di]) @ cut_levels) / float(np_s)
                fm = (rng.multinomial(nm_s, p_cut_spsa_m[di]) @ cut_levels) / float(nm_s)
                acc += (fp - fm) / (2.0 * c_spsa)
            errs[r] = (acc / float(K_local) - g_true) ** 2
        spsa_emp.append(float(np.sqrt(np.mean(errs))))
    out_curves["spsa"] = {
        "n_settings": 2 * K_local, "budgets": [int(x) for x in budgets], "rmse_empirical": spsa_emp,
    }

    return {"g_true": g_true, "K_local": K_local, "phi_wierichs": phi_wierichs, "m": m, "curves": out_curves}


# =====================================================================
# Experiment 4: Finite-Shot End-to-End QAOA MaxCut Optimization
# =====================================================================
def compute_noiseless_qaoa_optimum(sim: FastQAOASimulator, p: int, n_starts: int = 120, seed: int = 777) -> float:
    rng = np.random.default_rng(seed)
    best_r = 0.0
    bounds = [(0.0, np.pi)] * (2 * p)
    for _ in range(n_starts):
        x0 = rng.uniform(0.0, np.pi, size=2 * p)

        def neg_ratio(x):
            psi = sim.forward_single(x[:p], x[p:])
            return -float(np.sum((np.abs(psi) ** 2) * sim.cut_int)) / float(sim.maxcut_val)

        res = minimize(neg_ratio, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-8, "maxiter": 300})
        best_r = max(best_r, float(-res.fun))
    return best_r


OPT_METHOD_SEED_ID = {
    "causal_eqpsr": 0,
    "causal_dst1": 1,
    "stochastic_psr": 2,
    "wierichs_eqpsr": 3,
    "gate_psr": 4,
    "spsa": 5,
}


def _opt_single_run_worker(args):
    nodes_list, edges_list, p, M_comp, n_steps, lr, seed, method, m_id, run_id = args
    G = nx.Graph()
    G.add_nodes_from(nodes_list)
    G.add_edges_from(edges_list)
    sim = FastQAOASimulator(G)
    kg_loc, kb_loc = causal_cutoffs_unweighted(G, p)
    phi_w = wierichs_laplacian_bound(G)
    M_step = 2 * p * M_comp

    traj = np.zeros(n_steps + 1, dtype=np.float64)
    rng_init = np.random.default_rng(1000 + run_id)
    theta = rng_init.uniform(0.15, 0.55, size=2 * p).astype(np.float64)
    rng_shot = np.random.default_rng(seed + 10007 * m_id + 97 * run_id)

    psi0 = sim.forward_single(theta[:p], theta[p:])
    traj[0] = float(np.sum((np.abs(psi0) ** 2) * sim.cut_int)) / float(sim.maxcut_val)
    m_adam = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    settings_per_step = 0

    for step in range(1, n_steps + 1):
        if method == "spsa":
            ck = 0.15 / (step ** 0.101)
            ak = 0.25 / ((step + 10.0) ** 0.602)
            delta = rng_shot.choice([-1.0, 1.0], size=2 * p)
            tp, tm = theta + ck * delta, theta - ck * delta
            pp = np.abs(sim.forward_single(tp[:p], tp[p:])) ** 2
            pm = np.abs(sim.forward_single(tm[:p], tm[p:])) ** 2
            alloc2 = largest_remainder_shots(np.ones(2), M_step)
            fh = sim.sample_maxcut_F_batch(np.stack([pp, pm], axis=0), alloc2, rng_shot)
            g_vec = ((fh[0] - fh[1]) / (2.0 * ck)) / delta
            theta = theta + ak * g_vec
            settings_per_step = 2
        else:
            gammas, betas = theta[:p], theta[p:]
            grad_g = np.zeros(p, dtype=np.float64)
            grad_b = np.zeros(p, dtype=np.float64)
            step_settings = 0

            for ell in range(p):
                if method == "gate_psr":
                    probs_g = sim.gate_psr_probs_gamma(gammas, betas, ell)
                    alloc_g = largest_remainder_shots(np.ones(2 * sim.m), M_comp)
                    f_hat_g = sim.sample_maxcut_F_batch(probs_g, alloc_g, rng_shot)
                    grad_g[ell] = float(0.5 * np.sum(f_hat_g[0::2] - f_hat_g[1::2]))
                    step_settings += 2 * sim.m
                elif method == "stochastic_psr":
                    ke = kg_loc[ell]
                    esel = rng_shot.choice(sim.m, size=ke, replace=False)
                    probs_sel = sim.gate_psr_probs_gamma(gammas, betas, ell, selected_edges=esel)
                    alloc_g = largest_remainder_shots(np.ones(2 * ke), M_comp)
                    f_hat_g = sim.sample_maxcut_F_batch(probs_sel, alloc_g, rng_shot)
                    grad_g[ell] = float(0.5 * np.sum(f_hat_g[0::2] - f_hat_g[1::2]) * (sim.m / float(ke)))
                    step_settings += 2 * ke
                else:
                    if method == "causal_eqpsr":
                        s_arr, a_arr = eqpsr_rule(kg_loc[ell], c_ell=1.0)
                    elif method == "causal_dst1":
                        s_arr, a_arr = dst1_rule(kg_loc[ell], c_ell=1.0)
                    else:
                        s_arr, a_arr = eqpsr_rule(phi_w, c_ell=1.0)
                    K = len(s_arr)
                    probs_raw = sim.shifted_probs_layer_gamma(gammas, betas, ell, np.concatenate([s_arr, -s_arr]))
                    probs_inter = np.empty((2 * K, sim.dim), dtype=np.float64)
                    probs_inter[0::2], probs_inter[1::2] = probs_raw[:K], probs_raw[K:]
                    alloc_g = largest_remainder_shots(np.repeat(np.abs(a_arr), 2), M_comp)
                    f_hat_g = sim.sample_maxcut_F_batch(probs_inter, alloc_g, rng_shot)
                    grad_g[ell] = float(np.dot(a_arr, f_hat_g[0::2] - f_hat_g[1::2]))
                    step_settings += 2 * K

                if method == "gate_psr":
                    probs_b = sim.gate_psr_probs_beta(gammas, betas, ell)
                    alloc_b = largest_remainder_shots(np.ones(2 * sim.n), M_comp)
                    f_hat_b = sim.sample_maxcut_F_batch(probs_b, alloc_b, rng_shot)
                    grad_b[ell] = float(np.sum(f_hat_b[0::2] - f_hat_b[1::2]))
                    step_settings += 2 * sim.n
                elif method == "stochastic_psr":
                    kv = kb_loc[ell]
                    vsel = rng_shot.choice(sim.n, size=kv, replace=False)
                    probs_sel_b = sim.gate_psr_probs_beta(gammas, betas, ell, selected_qubits=vsel)
                    alloc_b = largest_remainder_shots(np.ones(2 * kv), M_comp)
                    f_hat_b = sim.sample_maxcut_F_batch(probs_sel_b, alloc_b, rng_shot)
                    grad_b[ell] = float(np.sum(f_hat_b[0::2] - f_hat_b[1::2]) * (sim.n / float(kv)))
                    step_settings += 2 * kv
                else:
                    if method == "causal_eqpsr":
                        s_arr, a_arr = eqpsr_rule(kb_loc[ell], c_ell=0.5)
                    elif method == "causal_dst1":
                        s_arr, a_arr = dst1_rule(kb_loc[ell], c_ell=0.5)
                    else:
                        s_arr, a_arr = eqpsr_rule(sim.n, c_ell=0.5)
                    K = len(s_arr)
                    probs_raw = sim.shifted_probs_layer_beta(gammas, betas, ell, np.concatenate([s_arr, -s_arr]))
                    probs_inter = np.empty((2 * K, sim.dim), dtype=np.float64)
                    probs_inter[0::2], probs_inter[1::2] = probs_raw[:K], probs_raw[K:]
                    alloc_b = largest_remainder_shots(np.repeat(np.abs(a_arr), 2), M_comp)
                    f_hat_b = sim.sample_maxcut_F_batch(probs_inter, alloc_b, rng_shot)
                    grad_b[ell] = float(np.dot(a_arr, f_hat_b[0::2] - f_hat_b[1::2]))
                    step_settings += 2 * K

            settings_per_step = step_settings
            g_vec = np.concatenate([grad_g, grad_b])
            m_adam = 0.9 * m_adam + 0.1 * g_vec
            v_adam = 0.999 * v_adam + 0.001 * (g_vec ** 2)
            theta = theta + lr * (m_adam / (1.0 - 0.9 ** step)) / (np.sqrt(v_adam / (1.0 - 0.999 ** step)) + 1e-8)

        psi_cur = sim.forward_single(theta[:p], theta[p:])
        traj[step] = float(np.sum((np.abs(psi_cur) ** 2) * sim.cut_int)) / float(sim.maxcut_val)

    return method, run_id, int(settings_per_step), traj


def run_noisy_qaoa_optimization(
    G: nx.Graph,
    p: int,
    M_comp: int = 120,
    n_steps: int = 60,
    n_runs: int = 20,
    lr: float = 0.06,
    seed: int = 4200,
) -> Dict[str, object]:
    sim = FastQAOASimulator(G)
    kg_loc, kb_loc = causal_cutoffs_unweighted(G, p)
    phi_w = wierichs_laplacian_bound(G)
    r_opt = compute_noiseless_qaoa_optimum(sim, p)
    M_step = 2 * p * M_comp

    methods = ["causal_eqpsr", "causal_dst1", "stochastic_psr", "wierichs_eqpsr", "gate_psr", "spsa"]
    nodes_list = list(G.nodes())
    edges_list = list(G.edges())
    tasks = [
        (nodes_list, edges_list, p, M_comp, n_steps, lr, seed, method, OPT_METHOD_SEED_ID[method], run_id)
        for method in methods
        for run_id in range(n_runs)
    ]

    raw_trajs = {m: np.zeros((n_runs, n_steps + 1), dtype=np.float64) for m in methods}
    sps_map: Dict[str, int] = {}
    n_workers = min(14, max(1, (os.cpu_count() or 4) // 2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for method, run_id, sps, traj in ex.map(_opt_single_run_worker, tasks):
            raw_trajs[method][run_id] = traj
            sps_map[method] = sps

    results_by_method: Dict[str, object] = {}
    for method in methods:
        trajectories = raw_trajs[method]
        mean_traj = np.mean(trajectories, axis=0)
        sem_traj = np.std(trajectories, axis=0, ddof=1) / np.sqrt(n_runs)
        results_by_method[method] = {
            "settings_per_step": int(sps_map[method]),
            "shots_per_step": int(M_step),
            "mean_r": mean_traj.tolist(),
            "sem_r": sem_traj.tolist(),
        }

    return {
        "n": sim.n, "m": sim.m, "p": p, "maxcut": sim.maxcut_val, "r_opt_noiseless": r_opt,
        "M_comp": M_comp, "M_step": M_step, "n_steps": n_steps, "n_runs": n_runs, "lr": lr,
        "K_gamma_local": kg_loc, "K_beta_local": kb_loc, "phi_wierichs": phi_w,
        "methods": results_by_method,
    }


# =====================================================================
# Plotting Figure 3 (Main Text) & Figures S2, S3 (Supplemental Material)
# =====================================================================
def plot_figure3_and_sm(
    exact_data: Dict[str, object],
    rmse_rr14_l2: Dict[str, object],
    rmse_sm_dict: Dict[str, Dict[str, object]],
    opt_rr14_p2: Dict[str, object],
    opt_path14_p3: Dict[str, object],
) -> None:
    set_prr_style()

    # Main Text Figure 3
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85))
    ax_a, ax_b, ax_c = axes
    x_psr = np.array(exact_data["psr"])
    y_eq = np.array(exact_data["eqpsr"])
    lim = 1.08 * max(float(np.max(np.abs(x_psr))), 1.0)
    ax_a.plot([-lim, lim], [-lim, lim], "--", color="#444444", lw=1.35, label="Exact identity", zorder=1)
    ax_a.plot(x_psr, y_eq, "o", color="#d95f02", ms=5.4, markerfacecolor="white", markeredgewidth=1.4, label="Causal PSR", zorder=3)
    ax_a.set_xlim(-lim, lim); ax_a.set_ylim(-lim, lim)
    ax_a.set_xlabel(r"Standard PSR $\partial_{\gamma_\ell}F$")
    ax_a.set_ylabel(r"Reconstructed $\partial_{\gamma_\ell}F$")
    ax_a.set_title("(a) Exactness Validation", pad=7)
    ax_a.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    ax_a.grid(True, ls=":", alpha=0.32)
    ax_a.text(
        0.05, 0.93, rf"$\max|\Delta|={exact_data['max_err_eqpsr']:.2e}$",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)

    cb = rmse_rr14_l2["curves"]
    budgets = np.array(cb["causal_eqpsr_wgt"]["budgets"], dtype=float)
    for key, fmt, col, lbl in [
        ("causal_eqpsr_wgt", "o-", "#d95f02", "Causal PSR"),
        ("wierichs_eqpsr_wgt", "^--", "#2ca02c", "GPSR (global cutoff)"),
        ("gate_psr", "D-.", "#1f5aa6", "Standard PSR"),
        ("stochastic_psr", "s--", "#6a51a3", "Stochastic PSR"),
        ("spsa", "v:", "#b2182b", "SPSA"),
    ]:
        ax_b.loglog(budgets, cb[key]["rmse_empirical"], fmt, color=col, lw=1.6, ms=5.1, markerfacecolor="white", markeredgewidth=1.3, label=lbl)
    ax_b.set_ylim(3.0e-3, 0.22)
    ax_b.set_xlabel(r"Total shots $M_{\mathrm{tot}}$")
    ax_b.set_ylabel("Gradient RMSE")
    ax_b.set_title("(b) Finite-Shot Gradient Error", pad=7)
    ax_b.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    ax_b.grid(True, which="major", ls=":", alpha=0.32)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=8.0)

    n_steps = opt_rr14_p2["n_steps"]
    steps_arr = np.arange(n_steps + 1)
    ax_c.axhline(opt_rr14_p2["r_opt_noiseless"], ls="--", lw=1.15, color="#333333", label="Noiseless reference")
    for key, ls_str, col, lbl, zord in [
        ("causal_eqpsr", "-", "#d95f02", "Causal PSR", 5),
        ("stochastic_psr", "--", "#6a51a3", "Stochastic PSR", 4),
        ("wierichs_eqpsr", "-.", "#2ca02c", "GPSR (global cutoff)", 3),
        ("gate_psr", ":", "#1f5aa6", "Standard PSR", 2),
    ]:
        md = opt_rr14_p2["methods"][key]
        xc = steps_arr * md["settings_per_step"]
        mr, sr = np.array(md["mean_r"]), np.array(md["sem_r"])
        ax_c.plot(xc, mr, ls=ls_str, color=col, lw=1.85, label=lbl, zorder=zord)
        ax_c.fill_between(xc, mr - sr, mr + sr, color=col, alpha=0.14, zorder=zord - 1)

    spsa_md = opt_rr14_p2["methods"]["spsa"]
    spsa_mean = np.array(spsa_md["mean_r"])
    x_spsa = steps_arr * spsa_md["settings_per_step"]
    ax_c.plot(x_spsa, spsa_mean, ls=":", color="#b2182b", lw=1.55, zorder=6)
    ax_c.plot(
        [int(x_spsa[-1])], [float(spsa_mean[-1])], marker="v", ls=":", color="#b2182b", ms=6.0,
        markerfacecolor="white", markeredgecolor="#b2182b", markeredgewidth=1.45, label="SPSA", zorder=7
    )
    ax_c.set_xlim(-120, 8400); ax_c.set_ylim(0.74, 0.905)
    ax_c.set_xlabel(r"Cumulative circuit settings $N_{\mathrm{cum}}$")
    ax_c.set_ylabel(r"Approximation ratio $\langle C_{\mathrm{MC}}\rangle / \mathrm{MaxCut}$")
    ax_c.set_title("(c) Finite-Shot QAOA Optimization", pad=7)
    ax_c.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    ax_c.grid(True, ls=":", alpha=0.32)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=7.9)
    fig.subplots_adjust(wspace=0.26, left=0.06, right=0.99, bottom=0.17, top=0.89)
    fig.savefig(FIG_DIR / "figure3.pdf")
    plt.close(fig)

    # Supplemental Material Figure S2
    fig_s2, axes_s2 = plt.subplots(1, 3, figsize=(13.6, 4.15))
    legend_handles_s2 = None
    for idx, (pkey, ptitle) in enumerate([("path12_l2", "(a) 1D Chain"), ("grid3x4_l3", "(b) 2D Grid"), ("rr14_l3", "(c) Random 3-regular")]):
        ax = axes_s2[idx]
        cdict = rmse_sm_dict[pkey]["curves"]
        b_arr = np.array(cdict["causal_eqpsr_wgt"]["budgets"], dtype=float)
        for key, fmt, col, lbl in [
            ("causal_eqpsr_wgt", "o-", "#d95f02", "Causal PSR"),
            ("causal_eqpsr_unif", "o:", "#f28e2b", "Causal PSR, uniform"),
            ("causal_dst1_wgt", "d--", "#e6ab02", "Causal DST-I"),
            ("wierichs_eqpsr_wgt", "^--", "#2ca02c", "GPSR (global cutoff)"),
            ("gate_psr", "D-.", "#1f5aa6", "Standard PSR"),
            ("stochastic_psr", "s--", "#6a51a3", "Stochastic PSR"),
            ("spsa", "v:", "#b2182b", "SPSA"),
        ]:
            ax.loglog(b_arr, cdict[key]["rmse_empirical"], fmt, color=col, lw=1.55, ms=4.9, markerfacecolor="white", markeredgewidth=1.25, label=lbl)
        ax.set_title(ptitle, pad=7)
        if idx == 1:
            ax.set_xlabel(r"Total shots $M_{\mathrm{tot}}$")
        if idx == 0:
            ax.set_ylabel("Gradient RMSE")
            legend_handles_s2 = ax.get_legend_handles_labels()
        ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
        ax.grid(True, which="major", ls=":", alpha=0.32)
    fig_s2.legend(
        legend_handles_s2[0], legend_handles_s2[1],
        loc="upper center", bbox_to_anchor=(0.525, 0.995), ncol=7,
        frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0, columnspacing=1.0, handletextpad=0.4
    )
    fig_s2.subplots_adjust(wspace=0.22, left=0.065, right=0.99, bottom=0.16, top=0.81)
    fig_s2.savefig(FIG_DIR / "figureS2_rmse_panels.pdf")
    plt.close(fig_s2)

    # Supplemental Material Figure S3
    fig_s3, axes_s3 = plt.subplots(2, 2, figsize=(11.6, 7.3))

    def _plot_s3_row(ax_step, ax_cum, opt_data, title_step, title_cum, xlim_cum, ylim_row):
        ns = opt_data["n_steps"]
        st = np.arange(ns + 1)
        for ax_cur in (ax_step, ax_cum):
            ax_cur.axhline(opt_data["r_opt_noiseless"], ls="--", lw=1.15, color="#333333", label="Noiseless reference")
        for key, ls_str, col, lbl, zord in [
            ("causal_eqpsr", "-", "#d95f02", "Causal PSR", 6),
            ("causal_dst1", "-.", "#e6ab02", "Causal DST-I", 5),
            ("stochastic_psr", "--", "#6a51a3", "Stochastic PSR", 4),
            ("wierichs_eqpsr", "-.", "#2ca02c", "GPSR (global cutoff)", 3),
            ("gate_psr", ":", "#1f5aa6", "Standard PSR", 2),
        ]:
            md = opt_data["methods"][key]
            sps = md["settings_per_step"]
            mr, sr = np.array(md["mean_r"]), np.array(md["sem_r"])
            ax_step.plot(st, mr, ls=ls_str, color=col, lw=1.75, label=lbl, zorder=zord)
            ax_step.fill_between(st, mr - sr, mr + sr, color=col, alpha=0.14, zorder=zord - 1)
            xc = st * sps
            ax_cum.plot(xc, mr, ls=ls_str, color=col, lw=1.75, label=lbl, zorder=zord)
            ax_cum.fill_between(xc, mr - sr, mr + sr, color=col, alpha=0.14, zorder=zord - 1)

        spsa_md = opt_data["methods"]["spsa"]
        spsa_m, spsa_s = np.array(spsa_md["mean_r"]), np.array(spsa_md["sem_r"])
        ax_step.plot(st, spsa_m, ls=":", color="#b2182b", lw=1.65, label="SPSA", zorder=7)
        ax_step.fill_between(st, spsa_m - spsa_s, spsa_m + spsa_s, color="#b2182b", alpha=0.12, zorder=6)
        x_sp = st * spsa_md["settings_per_step"]
        ax_cum.plot(x_sp, spsa_m, ls=":", color="#b2182b", lw=1.55, zorder=7)
        ax_cum.plot(
            [int(x_sp[-1])], [float(spsa_m[-1])], marker="v", ls=":", color="#b2182b", ms=5.8,
            markerfacecolor="white", markeredgecolor="#b2182b", markeredgewidth=1.4, label="SPSA", zorder=8
        )
        ax_step.set_xlim(0, ns); ax_step.set_ylim(*ylim_row); ax_step.set_title(title_step, pad=6)
        ax_step.set_xlabel(r"Optimization iteration $t$"); ax_step.set_ylabel(r"Approximation ratio $\langle C_{\mathrm{MC}}\rangle / \mathrm{MaxCut}$")
        ax_step.tick_params(axis="both", which="both", direction="in", top=True, right=True); ax_step.grid(True, ls=":", alpha=0.32)
        ax_step.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#cccccc", fontsize=7.8)

        ax_cum.set_xlim(-xlim_cum * 0.015, xlim_cum); ax_cum.set_ylim(*ylim_row); ax_cum.set_title(title_cum, pad=6)
        ax_cum.set_xlabel(r"Cumulative circuit settings $N_{\mathrm{cum}}$"); ax_cum.set_ylabel(r"Approximation ratio $\langle C_{\mathrm{MC}}\rangle / \mathrm{MaxCut}$")
        ax_cum.tick_params(axis="both", which="both", direction="in", top=True, right=True); ax_cum.grid(True, ls=":", alpha=0.32)
        ax_cum.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#cccccc", fontsize=7.8)

    _plot_s3_row(axes_s3[0, 0], axes_s3[0, 1], opt_rr14_p2, "(a) Random 3-regular versus iteration", "(b) Random 3-regular versus settings", 8400, (0.74, 0.905))
    _plot_s3_row(axes_s3[1, 0], axes_s3[1, 1], opt_path14_p3, "(c) 1D Chain versus iteration", "(d) 1D Chain versus settings", 9720, (0.58, 0.905))
    fig_s3.tight_layout(pad=1.35)
    fig_s3.savefig(FIG_DIR / "figureS3_noisy_opt_detail.pdf")
    plt.close(fig_s3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot-from-json", action="store_true", help="Regenerate all 5 PDFs from saved JSON without re-running Monte Carlo.")
    args = parser.parse_args()

    out_json = CODE_DIR / "prr_revision_benchmark_results.json"
    if args.replot_from_json:
        with open(out_json, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        plot_scaling_figures(payload["scaling_p6"])
        plot_figure3_and_sm(
            payload["exactness_rr14_p3_l2"],
            payload["rmse_rr14_p3_l2"],
            payload["rmse_sm"],
            payload["noisy_opt_rr14_p2"],
            payload["noisy_opt_path14_p3"],
        )
        print("Regenerated all 5 publication figures from prr_revision_benchmark_results.json.")
        return

    t_all = time.time()
    scaling_data = run_scaling_benchmarks(p=6, seed=1234)
    plot_scaling_figures(scaling_data)
    exact_data = run_exactness_scatter_data(seed=1234, trials=40)
    sm_s1, sm_s2 = run_sm_tables_s1_s2()
    noncomm_data = run_noncommuting_objective_benchmarks(trials=40)

    print("\n[4/5] Running projective multinomial shot-noise RMSE benchmarks...")
    gammas_bench, betas_bench = [0.35, 0.62, 0.81], [0.51, 0.33, 0.21]
    G_rr14 = nx.random_regular_graph(3, 14, seed=42)
    G_path12 = nx.path_graph(12)
    G_grid3x4 = nx.convert_node_labels_to_integers(nx.grid_2d_graph(3, 4))

    rmse_rr14_l2 = eval_slice_rmse_suite(
        G_rr14, p=3, ell_1idx=2, gammas=gammas_bench, betas=betas_bench,
        K_local=13, phi_wierichs=wierichs_laplacian_bound(G_rr14),
        spsa_seed_base=77000, spsr_seed_base=88000,
    )
    rmse_sm_dict = {
        "path12_l2": eval_slice_rmse_suite(
            G_path12, p=3, ell_1idx=2, gammas=gammas_bench, betas=betas_bench,
            K_local=5, phi_wierichs=wierichs_laplacian_bound(G_path12),
            spsa_seed_base=88000 + 17 * 5, spsr_seed_base=88000,
        ),
        "grid3x4_l3": eval_slice_rmse_suite(
            G_grid3x4, p=3, ell_1idx=3, gammas=gammas_bench, betas=betas_bench,
            K_local=7, phi_wierichs=wierichs_laplacian_bound(G_grid3x4),
            spsa_seed_base=88000 + 17 * 7, spsr_seed_base=88000,
        ),
        "rr14_l3": eval_slice_rmse_suite(
            G_rr14, p=3, ell_1idx=3, gammas=gammas_bench, betas=betas_bench,
            K_local=5, phi_wierichs=wierichs_laplacian_bound(G_rr14),
            spsa_seed_base=88000 + 17 * 5, spsr_seed_base=88000,
        ),
    }

    print("\n[5/5] Running finite-shot end-to-end QAOA MaxCut optimizations...")
    opt_rr14_p2 = run_noisy_qaoa_optimization(G_rr14, p=2, M_comp=120, n_steps=60, n_runs=20, lr=0.06, seed=4200)
    opt_path14_p3 = run_noisy_qaoa_optimization(nx.path_graph(14), p=3, M_comp=120, n_steps=60, n_runs=20, lr=0.06, seed=5200)

    plot_figure3_and_sm(exact_data, rmse_rr14_l2, rmse_sm_dict, opt_rr14_p2, opt_path14_p3)

    payload = {
        "scaling_p6": scaling_data,
        "exactness_rr14_p3_l2": exact_data,
        "sm_table_s1": sm_s1,
        "sm_table_s2": sm_s2,
        "noncommuting_objectives_rr14_p3": noncomm_data,
        "rmse_rr14_p3_l2": rmse_rr14_l2,
        "rmse_sm": rmse_sm_dict,
        "noisy_opt_rr14_p2": opt_rr14_p2,
        "noisy_opt_path14_p3": opt_path14_p3,
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nAll benchmarks completed in {time.time() - t_all:.1f}s. Saved JSON to {out_json}")


if __name__ == "__main__":
    main()

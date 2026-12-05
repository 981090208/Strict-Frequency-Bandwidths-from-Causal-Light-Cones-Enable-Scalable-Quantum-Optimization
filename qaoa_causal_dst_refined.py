
"""
QAOA causal-DST verification toolkit (revised).

Key upgrades over the original notebook:
1. Adds mixer-side (beta-slice) bandwidth bounds, DST rules, and PSR baselines.
2. Adds full-gradient utilities for (gamma, beta).
3. Fixes the spectrum check so it uses the correct fundamental period when the
   frequency lattice step is not 1.
4. Generalizes the old integer-only gcd compression into a rational/integer
   lattice-step compression. The old dst_mode="gcd" remains supported.
5. Tightens semantics: the DST rule is marked exact only when the single-slice
   spectrum lies on an inferred rational lattice or on a supplied known common
   frequency lattice. For incommensurate frequencies, exact DST-I is not certified.
6. Adds extra experiments:
   - beta-side exactness
   - full-gradient exactness
   - actual-vs-bound spectral support report
   - fixed-instance shot-noise RMSE-vs-budget scaling
   - exactness boundary suite (integer / rational / commensurate irrational / incommensurate)
   - full-gradient scaling including beta terms
"""

from __future__ import annotations

import itertools
from collections import deque
from fractions import Fraction
from functools import reduce
from math import gcd
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


# ---------------------------------------------------------------------
# Global numeric settings
# ---------------------------------------------------------------------

MAX_QAOA_N = 22


# ---------------------------------------------------------------------
# Basic graph / weight utilities
# ---------------------------------------------------------------------

WeightLike = Union[int, float, Fraction]
Edge = Tuple[object, object]


def norm_edge(e: Tuple[object, object]) -> Edge:
    """Normalize an undirected edge into a canonical tuple (u, v) with u <= v."""
    u, v = e
    return (u, v) if u <= v else (v, u)


def edges_list(G: nx.Graph) -> List[Edge]:
    """Return the normalized edge list of a simple graph."""
    if G.is_multigraph():
        raise TypeError("Expect a simple nx.Graph, not a MultiGraph.")
    return [norm_edge(e) for e in G.edges()]


def _normalize_weight_dict(weights: Optional[Dict[Tuple[object, object], WeightLike]]) -> Dict[Edge, WeightLike]:
    if weights is None:
        return {}
    return {norm_edge(k): v for k, v in weights.items()}


def weights_on_graph(
    G: nx.Graph,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    default: WeightLike = 1.0,
    preserve_type: bool = False,
) -> Dict[Edge, WeightLike]:
    """
    Return a weight dict defined on all normalized edges of G.

    Parameters
    ----------
    preserve_type:
        If False (default), all values are cast to float.
        If True, preserve int / Fraction / float values.
    """
    E = edges_list(G)
    w_norm = _normalize_weight_dict(weights)
    out = {}
    for e in E:
        val = w_norm.get(e, default)
        out[e] = val if preserve_type else float(val)
    return out


def build_path_graph(n: int = 10) -> nx.Graph:
    return nx.path_graph(n)


def build_cycle_graph(n: int = 10) -> nx.Graph:
    return nx.cycle_graph(n)


def build_grid_graph(Lx: int = 4, Ly: int = 4) -> nx.Graph:
    return nx.grid_2d_graph(Lx, Ly)


def build_er_graph(n: int = 14, c: float = 3.0, seed: int = 7, min_edges: int = 1) -> nx.Graph:
    """
    ER graph with p = c / (n - 1), so the expected average degree is about c.
    Returns the connected component with the largest number of edges.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    p_edge = float(c) / float(max(1, n - 1))
    G = nx.erdos_renyi_graph(n, p_edge, seed=seed)
    if G.number_of_edges() < min_edges:
        raise ValueError("ER graph has too few edges; increase c or n.")
    Gc = max((G.subgraph(cc).copy() for cc in nx.connected_components(G)), key=lambda H: H.number_of_edges())
    return Gc


def build_random_regular_graph(
    n: int,
    d: int = 3,
    seed: int = 0,
    ensure_connected: bool = True,
    max_tries: int = 50,
) -> nx.Graph:
    """
    Generate a random d-regular graph with maximum degree exactly d.
    Must satisfy n*d even.
    """
    if d < 0 or d >= n:
        raise ValueError(f"Require 0 <= d < n, got d={d}, n={n}.")
    if (n * d) % 2 != 0:
        raise ValueError(f"Need n*d even for a d-regular graph, got n={n}, d={d}.")
    rng = np.random.default_rng(seed)

    G = None
    for _ in range(max_tries):
        s = int(rng.integers(0, 10**9))
        G = nx.random_regular_graph(d, n, seed=s)
        if not ensure_connected or nx.is_connected(G):
            return G

    largest_cc = max(nx.connected_components(G), key=len)
    return G.subgraph(largest_cc).copy()


def make_integer_weights(G: nx.Graph, low: int = 1, high: int = 3, seed: int = 0) -> Dict[Edge, int]:
    rng = np.random.default_rng(seed)
    return {e: int(rng.integers(low, high + 1)) for e in edges_list(G)}


def make_real_weights(G: nx.Graph, low: float = 0.7, high: float = 1.3, seed: int = 0) -> Dict[Edge, float]:
    rng = np.random.default_rng(seed)
    return {e: float(rng.uniform(low, high)) for e in edges_list(G)}


def make_rational_weights(
    G: nx.Graph,
    numerators: Sequence[int] = (1, 2, 3),
    denominators: Sequence[int] = (1, 2, 3),
    seed: int = 0,
) -> Dict[Edge, Fraction]:
    """
    Sample rational weights a / b uniformly from the provided numerator / denominator pools.
    """
    rng = np.random.default_rng(seed)
    out: Dict[Edge, Fraction] = {}
    for e in edges_list(G):
        a = int(rng.choice(numerators))
        b = int(rng.choice(denominators))
        out[e] = Fraction(a, b)
    return out


def make_commensurate_irrational_weights(
    G: nx.Graph,
    lattice_unit: float = float(np.sqrt(2.0)),
) -> Dict[Edge, float]:
    """Return irrational weights on one known common frequency lattice."""
    return {e: float(lattice_unit) for e in edges_list(G)}


def make_incommensurate_weights(G: nx.Graph) -> Dict[Edge, float]:
    """Return deterministic weights containing both 1 and sqrt(2)."""
    E = edges_list(G)
    if len(E) < 2:
        raise ValueError("The incommensurate boundary case requires at least two edges.")
    pattern = (1.0, float(np.sqrt(2.0)))
    return {e: pattern[i % 2] for i, e in enumerate(E)}


def plot_graph_with_weights(G: nx.Graph, weights: Optional[Dict[Tuple[object, object], WeightLike]] = None, title: str = "Graph with edge weights") -> None:
    """
    Visualize the graph and edge weights.

    If nodes are 2D tuples (grid_2d_graph), use geometric coordinates; otherwise use spring_layout.
    """
    nodes = list(G.nodes())
    use_geom = bool(nodes) and all(isinstance(n, tuple) and len(n) == 2 for n in nodes)
    pos = {n: n for n in nodes} if use_geom else nx.spring_layout(G, seed=42)

    E = edges_list(G)
    wdict = weights_on_graph(G, weights, default=1.0)

    plt.figure(figsize=(6, 4))
    nx.draw_networkx_nodes(G, pos, node_size=280)
    nx.draw_networkx_labels(G, pos, font_size=8)

    widths = np.array([abs(wdict[e]) for e in E], dtype=float)
    widths = np.clip(widths, 0.6, None)
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.75)

    edge_labels = {e: f"{wdict[e]:.2g}" for e in E}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7)

    plt.title(title)
    plt.axis("off")
    if use_geom:
        plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# Rational-spectrum helpers
# ---------------------------------------------------------------------

def _lcm(a: int, b: int) -> int:
    a = int(abs(a))
    b = int(abs(b))
    if a == 0 or b == 0:
        return 0
    return a * b // gcd(a, b)


def _lcm_many(values: Iterable[int]) -> int:
    vals = [int(abs(v)) for v in values if int(abs(v)) != 0]
    if not vals:
        return 1
    return reduce(_lcm, vals)


def ceil_fraction(fr: Fraction) -> int:
    return int(-(-fr.numerator // fr.denominator))


def as_fraction(x: WeightLike, max_denominator: int = 4096, tol: float = 1e-12) -> Optional[Fraction]:
    """
    Convert x to Fraction if it is exactly / stably rational enough.
    Returns None if x appears irrational at the given tolerance.
    """
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x), 1)
    if isinstance(x, (float, np.floating)):
        xf = float(x)
        if not np.isfinite(xf):
            raise ValueError(f"Non-finite numeric value encountered: {xf}")
        fr = Fraction(str(xf)).limit_denominator(max_denominator)
        if abs(float(fr) - xf) <= tol:
            return fr
        return None
    try:
        fr = Fraction(x)  # type: ignore[arg-type]
        return fr
    except Exception:
        return None


def fraction_gcd(values: Sequence[Fraction]) -> Optional[Fraction]:
    """
    Greatest positive rational c such that each value / c is an integer.
    Works for positive rational values. Returns None for an empty list.
    """
    vals = [Fraction(v) for v in values if Fraction(v) != 0]
    if not vals:
        return None
    common_den = _lcm_many([v.denominator for v in vals])
    nums = [int(v * common_den) for v in vals]
    g_num = reduce(gcd, [abs(n) for n in nums])
    return Fraction(g_num, common_den)


def infer_local_spacing_info(
    spacings: Sequence[WeightLike],
    *,
    max_denominator: int = 4096,
    tol: float = 1e-12,
) -> Dict[str, object]:
    """
    Infer rational-lattice structure from local spectral diameters / spacings.

    Returns
    -------
    {
      "is_rational": bool,
      "spacing_fractions": list[Fraction] | None,
      "freq_step_frac": Fraction | None,
      "all_integral": bool,
      "integer_lattice_step": int | None,
    }
    """
    fracs: List[Fraction] = []
    for x in spacings:
        fr = as_fraction(x, max_denominator=max_denominator, tol=tol)
        if fr is None:
            return {
                "is_rational": False,
                "spacing_fractions": None,
                "freq_step_frac": None,
                "all_integral": False,
                "integer_lattice_step": None,
            }
        fracs.append(abs(fr))

    step = fraction_gcd(fracs)
    all_integral = all(fr.denominator == 1 for fr in fracs)
    integer_step = int(step) if (step is not None and step.denominator == 1) else None

    return {
        "is_rational": True,
        "spacing_fractions": fracs,
        "freq_step_frac": step,
        "all_integral": all_integral,
        "integer_lattice_step": integer_step,
    }


# ---------------------------------------------------------------------
# Line-graph geometry helpers
# ---------------------------------------------------------------------

def build_incident_edge_index(G: nx.Graph) -> Dict[object, List[Edge]]:
    incident = {v: [] for v in G.nodes()}
    for e in edges_list(G):
        u, v = e
        incident[u].append(e)
        incident[v].append(e)
    return incident


def edge_ball_on_line_graph(
    G: nx.Graph,
    center_edge: Edge,
    radius: int,
    *,
    incident: Optional[Dict[object, List[Edge]]] = None,
) -> List[Edge]:
    """
    Return the set of edges in the line-graph ball B_radius(center_edge), without explicitly
    constructing the line graph.
    """
    if radius < 0:
        raise ValueError("radius must be >= 0")
    center_edge = norm_edge(center_edge)
    if incident is None:
        incident = build_incident_edge_index(G)

    dist = {center_edge: 0}
    q = deque([center_edge])

    while q:
        e = q.popleft()
        d = dist[e]
        if d == radius:
            continue
        u, v = e
        for en in itertools.chain(incident[u], incident[v]):
            if en in dist:
                continue
            dist[en] = d + 1
            q.append(en)

    return list(dist.keys())


def vertex_support_of_edge_set(S: Sequence[Edge]) -> List[object]:
    verts = set()
    for u, v in S:
        verts.add(u)
        verts.add(v)
    return list(verts)


def _line_graph_ball_summaries(
    G: nx.Graph,
    radius: int,
    *,
    edge_costs_float: Dict[Edge, float],
    edge_costs_frac: Optional[Dict[Edge, Fraction]] = None,
) -> List[Dict[str, object]]:
    incident = build_incident_edge_index(G)
    rows = []

    for e0 in edges_list(G):
        ball = edge_ball_on_line_graph(G, e0, radius, incident=incident)
        verts = vertex_support_of_edge_set(ball)

        sum_float = float(sum(edge_costs_float[e] for e in ball))
        if edge_costs_frac is None:
            sum_frac = None
        else:
            sum_frac = sum((edge_costs_frac[e] for e in ball), start=Fraction(0, 1))

        rows.append(
            {
                "center_edge": e0,
                "ball_edges": tuple(ball),
                "ball_vertices": tuple(verts),
                "ball_edge_size": len(ball),
                "ball_vertex_size": len(verts),
                "edge_sum_float": sum_float,
                "edge_sum_frac": sum_frac,
            }
        )

    return rows


# ---------------------------------------------------------------------
# Geometry-limited bandwidth bounds
# ---------------------------------------------------------------------

def line_graph_contact_bandwidth_bound(
    G: nx.Graph,
    p: int,
    ell: int,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    tol: float = 1e-12,
    max_denominator: int = 4096,
) -> Dict[str, object]:
    """
    Cost-parameter (gamma-slice) bandwidth bound.

    Uses the contact-region edge sum:
        K_{ell,gamma}^{(w)} = max_{e0 in E} sum_{e in B_{p-ell}(e0)} Delta_e
    where ell is 0-based, so the line-graph radius is R = p - ell.

    Returns a dict with both float and exact-rational metadata when available.
    """
    if G.is_multigraph():
        raise TypeError("Expect a simple nx.Graph, not a MultiGraph.")
    if not (0 <= ell < p):
        raise ValueError(f"ell must satisfy 0 <= ell < p. Got ell={ell}, p={p}.")

    E = edges_list(G)
    if not E:
        return {
            "param_type": "gamma",
            "K_w": 0.0,
            "K_frac": Fraction(0, 1),
            "K_int": 0,
            "R": int(p - ell),
            "center_edge": None,
            "max_ball_size": 0,
            "max_vertex_support": 0,
            "is_rational_spectrum": True,
            "all_local_spacings_integral": True,
            "freq_step_frac": Fraction(1, 1),
            "integer_lattice_step": 1,
        }

    R = p - ell
    w_float = weights_on_graph(G, weights, default=1.0, preserve_type=False)
    delta_float = {e: 2.0 * abs(float(w_float[e])) for e in E}
    local_spacings_float = tuple(delta_float[e] for e in E)

    w_pres = weights_on_graph(G, weights, default=1, preserve_type=True)
    delta_fracs: Dict[Edge, Fraction] = {}
    rational_ok = True
    for e in E:
        fr = as_fraction(2 * w_pres[e], max_denominator=max_denominator, tol=tol)
        if fr is None:
            rational_ok = False
            break
        delta_fracs[e] = abs(fr)

    spacing_info = infer_local_spacing_info(
        [delta_fracs[e] for e in E] if rational_ok else list(delta_float.values()),
        max_denominator=max_denominator,
        tol=tol,
    )

    rows = _line_graph_ball_summaries(
        G,
        R,
        edge_costs_float=delta_float,
        edge_costs_frac=delta_fracs if rational_ok else None,
    )

    if rational_ok:
        winner = max(rows, key=lambda row: row["edge_sum_frac"])  # type: ignore[index]
        K_frac = winner["edge_sum_frac"]  # type: ignore[index]
        K_w = float(K_frac)
        K_int = ceil_fraction(K_frac)
    else:
        winner = max(rows, key=lambda row: row["edge_sum_float"])  # type: ignore[index]
        K_frac = None
        K_w = float(winner["edge_sum_float"])  # type: ignore[index]
        K_int = int(np.ceil(K_w - 1e-12))

    return {
        "param_type": "gamma",
        "K_w": K_w,
        "K_frac": K_frac,
        "K_int": K_int,
        "R": int(R),
        "center_edge": winner["center_edge"],
        "max_ball_size": int(winner["ball_edge_size"]),
        "max_vertex_support": int(winner["ball_vertex_size"]),
        "ball_edges": winner["ball_edges"],
        "ball_vertices": winner["ball_vertices"],
        "local_spacings": local_spacings_float,
        "is_rational_spectrum": bool(spacing_info["is_rational"]),
        "all_local_spacings_integral": bool(spacing_info["all_integral"]),
        "freq_step_frac": spacing_info["freq_step_frac"],
        "integer_lattice_step": spacing_info["integer_lattice_step"],
    }


def mixer_parameter_bandwidth_bound(
    G: nx.Graph,
    p: int,
    ell: int,
    mixer_site_spacings: Optional[Dict[object, WeightLike]] = None,
    tol: float = 1e-12,
    max_denominator: int = 4096,
) -> Dict[str, object]:
    """
    Mixer-parameter (beta-slice) bandwidth bound.

    Standard QAOA mixer:
        B = sum_v X_v, so local mixer spectral diameters are Delta_v^(B) = 2.

    Theorem-S8-style induced-vertex bound:
        K_{ell,beta}^{(w)} = max_{e0 in E} sum_{v in V(B_{r_ell}(e0))} Delta_v^(B),
        r_ell = p - 1 - ell
    """
    if G.is_multigraph():
        raise TypeError("Expect a simple nx.Graph, not a MultiGraph.")
    if not (0 <= ell < p):
        raise ValueError(f"ell must satisfy 0 <= ell < p. Got ell={ell}, p={p}.")

    E = edges_list(G)
    r_ell = p - 1 - ell

    if mixer_site_spacings is None:
        site_spacings_pres = {v: 2 for v in G.nodes()}
    else:
        site_spacings_pres = {v: mixer_site_spacings[v] for v in G.nodes()}

    site_spacings_float = {v: float(site_spacings_pres[v]) for v in G.nodes()}
    local_spacings_float = tuple(site_spacings_float[v] for v in G.nodes())

    site_spacings_frac: Dict[object, Fraction] = {}
    rational_ok = True
    for v in G.nodes():
        fr = as_fraction(site_spacings_pres[v], max_denominator=max_denominator, tol=tol)
        if fr is None:
            rational_ok = False
            break
        site_spacings_frac[v] = abs(fr)

    spacing_info = infer_local_spacing_info(
        list(site_spacings_frac.values()) if rational_ok else list(site_spacings_float.values()),
        max_denominator=max_denominator,
        tol=tol,
    )

    if not E:
        # Edge-centered formulation degenerates on an edgeless graph. In that case the cost Hamiltonian is zero
        # and beta has no effect on the objective <C>. The slice is constant.
        zero_frac = Fraction(0, 1) if rational_ok else None
        return {
            "param_type": "beta",
            "K_w": 0.0,
            "K_frac": zero_frac,
            "K_int": 0,
            "r_ell": int(r_ell),
            "center_edge": None,
            "max_ball_size": 0,
            "max_vertex_support": 0,
            "ball_edges": tuple(),
            "ball_vertices": tuple(),
            "is_rational_spectrum": bool(spacing_info["is_rational"]),
            "all_local_spacings_integral": bool(spacing_info["all_integral"]),
            "freq_step_frac": spacing_info["freq_step_frac"],
            "integer_lattice_step": spacing_info["integer_lattice_step"],
        }

    incident = build_incident_edge_index(G)
    rows: List[Dict[str, object]] = []
    for e0 in E:
        ball = edge_ball_on_line_graph(G, e0, r_ell, incident=incident)
        verts = vertex_support_of_edge_set(ball)

        K_float = float(sum(site_spacings_float[v] for v in verts))
        if rational_ok:
            K_frac = sum((site_spacings_frac[v] for v in verts), start=Fraction(0, 1))
        else:
            K_frac = None

        rows.append(
            {
                "center_edge": e0,
                "ball_edges": tuple(ball),
                "ball_vertices": tuple(verts),
                "ball_edge_size": len(ball),
                "ball_vertex_size": len(verts),
                "vertex_sum_float": K_float,
                "vertex_sum_frac": K_frac,
            }
        )

    if rational_ok:
        winner = max(rows, key=lambda row: row["vertex_sum_frac"])  # type: ignore[index]
        K_frac = winner["vertex_sum_frac"]  # type: ignore[index]
        K_w = float(K_frac)
        K_int = ceil_fraction(K_frac)
    else:
        winner = max(rows, key=lambda row: row["vertex_sum_float"])  # type: ignore[index]
        K_frac = None
        K_w = float(winner["vertex_sum_float"])  # type: ignore[index]
        K_int = int(np.ceil(K_w - 1e-12))

    return {
        "param_type": "beta",
        "K_w": K_w,
        "K_frac": K_frac,
        "K_int": K_int,
        "r_ell": int(r_ell),
        "center_edge": winner["center_edge"],
        "max_ball_size": int(winner["ball_edge_size"]),
        "max_vertex_support": int(winner["ball_vertex_size"]),
        "ball_edges": winner["ball_edges"],
        "ball_vertices": winner["ball_vertices"],
        "local_spacings": local_spacings_float,
        "is_rational_spectrum": bool(spacing_info["is_rational"]),
        "all_local_spacings_integral": bool(spacing_info["all_integral"]),
        "freq_step_frac": spacing_info["freq_step_frac"],
        "integer_lattice_step": spacing_info["integer_lattice_step"],
    }


def bandwidth_bound(
    G: nx.Graph,
    p: int,
    ell: int,
    *,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    mixer_site_spacings: Optional[Dict[object, WeightLike]] = None,
    tol: float = 1e-12,
    max_denominator: int = 4096,
) -> Dict[str, object]:
    if param_type == "gamma":
        return line_graph_contact_bandwidth_bound(
            G, p, ell, weights=weights, tol=tol, max_denominator=max_denominator
        )
    if param_type == "beta":
        return mixer_parameter_bandwidth_bound(
            G,
            p,
            ell,
            mixer_site_spacings=mixer_site_spacings,
            tol=tol,
            max_denominator=max_denominator,
        )
    raise ValueError("param_type must be 'gamma' or 'beta'")


# ---------------------------------------------------------------------
# DST-I nodes / weights and exact lattice compression
# ---------------------------------------------------------------------

def dst_I_weights(K: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return DST-I weights alpha[1..K] and nodes s[1..K].
    """
    if K <= 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    s = np.pi * np.arange(1, K + 1) / (K + 1)
    omegas = np.arange(1, K + 1, dtype=float)[:, None]
    S = np.sin(omegas * s[None, :])
    alpha = (omegas * S).sum(axis=0) / (K + 1)
    return alpha.astype(float), s.astype(float)


def dst_rule_from_bandinfo(
    info: Dict[str, object],
    *,
    dst_mode: str = "auto",
    exact: bool = True,
    known_lattice_step: Optional[float] = None,
) -> Dict[str, object]:
    """
    Build a DST rule from a bandwidth-bound dict.

    Modes
    -----
    - dst_mode="paper":
        Use unit lattice step c = 1. Exact only if all local spacings are integral.
        This matches the main-text integer-grid construction with K = ceil(K_w).
    - dst_mode="gcd":
        Backward-compatible integer compression. Uses c = integer_lattice_step if available,
        otherwise falls back to c = 1 for integral spectra.
    - dst_mode="auto":
        General rational/integer lattice compression with c = freq_step_frac.
        This strictly generalizes the old "gcd" mode.

    A positive known_lattice_step may be supplied in auto mode when a common
    physical-frequency lattice is known analytically but is not rational.

    Exact-rule semantics
    --------------------
    The returned metadata reports whether the chosen mode certifies an exact
    DST-I rule *independently* of the `exact` runtime flag. If exact=True and
    certification fails, a ValueError is raised.
    """
    if dst_mode not in ("paper", "gcd", "auto"):
        raise ValueError("dst_mode must be one of {'paper', 'gcd', 'auto'}")

    supplied_lattice_step: Optional[float] = None
    if known_lattice_step is not None:
        if dst_mode != "auto":
            raise ValueError("known_lattice_step is supported only with dst_mode='auto'.")
        supplied_lattice_step = float(known_lattice_step)
        if not np.isfinite(supplied_lattice_step) or supplied_lattice_step <= 0:
            raise ValueError("known_lattice_step must be a finite positive number.")
        local_spacings = np.asarray(info.get("local_spacings", ()), dtype=float)
        if local_spacings.size:
            ratios = local_spacings / supplied_lattice_step
            if not np.all(np.isclose(ratios, np.rint(ratios), rtol=1e-10, atol=1e-10)):
                raise ValueError("The supplied lattice step is incompatible with the local spectral spacings.")

    K_w = float(info["K_w"])
    K_frac = info.get("K_frac", None)
    all_integral = bool(info.get("all_local_spacings_integral", False))
    freq_step_frac = info.get("freq_step_frac", None)
    integer_lattice_step = info.get("integer_lattice_step", None)

    if supplied_lattice_step is not None:
        exact_rule = True
        exact_reason = "exactness certified by a supplied known frequency-lattice step"
    elif dst_mode == "paper":
        exact_rule = all_integral
        exact_reason = "integer-grid exactness requires all local spacings to be integral"
    elif dst_mode == "gcd":
        exact_rule = (integer_lattice_step is not None) or all_integral
        exact_reason = "gcd compression certifies exactness only for integral spectra"
    else:
        exact_rule = freq_step_frac is not None
        exact_reason = "auto mode certifies exactness only on an inferred rational frequency lattice"

    if K_w <= 0:
        zero_step = supplied_lattice_step if supplied_lattice_step is not None else 1.0
        return {
            "coeffs": np.array([], dtype=float),
            "shifts": np.array([], dtype=float),
            "K_modes": 0,
            "lattice_step": zero_step,
            "lattice_step_frac": None if supplied_lattice_step is not None else Fraction(1, 1),
            "dst_mode": dst_mode,
            "exact_rule": True,
            "exact_rule_reason": "zero-bandwidth slice",
        }

    if supplied_lattice_step is not None:
        lattice_step = supplied_lattice_step
        lattice_step_frac = None
        K_modes = int(np.ceil(K_w / lattice_step - 1e-12))
    else:
        if dst_mode == "paper":
            if exact and not exact_rule:
                raise ValueError(
                    "dst_mode='paper' is exact only when the slice frequencies lie on the integer grid. "
                    "Use dst_mode='auto' for rational lattices."
                )
            lattice_step_frac = Fraction(1, 1)
        elif dst_mode == "gcd":
            if integer_lattice_step is not None:
                lattice_step_frac = Fraction(int(integer_lattice_step), 1)
            elif all_integral:
                lattice_step_frac = Fraction(1, 1)
            else:
                if exact:
                    raise ValueError(
                        "dst_mode='gcd' only supports integral spectra / integer lattice compression. "
                        "Use dst_mode='auto' for rational lattices."
                    )
                lattice_step_frac = Fraction(1, 1)
        else:  # auto
            if freq_step_frac is None:
                if exact:
                    raise ValueError(
                        "Cannot certify an exact DST-I rule because no common frequency lattice was inferred."
                    )
                lattice_step_frac = Fraction(1, 1)
            else:
                lattice_step_frac = Fraction(freq_step_frac)

        if lattice_step_frac <= 0:
            raise ValueError("Inferred lattice step must be positive.")

        if K_frac is not None:
            ratio = Fraction(K_frac, lattice_step_frac)
            K_modes = ceil_fraction(ratio)
        else:
            K_modes = int(np.ceil(K_w / float(lattice_step_frac) - 1e-12))
        lattice_step = float(lattice_step_frac)

    alpha, s = dst_I_weights(K_modes)
    coeffs = lattice_step * alpha
    shifts = s / lattice_step

    return {
        "coeffs": coeffs.astype(float),
        "shifts": shifts.astype(float),
        "K_modes": int(K_modes),
        "lattice_step": lattice_step,
        "lattice_step_frac": lattice_step_frac,
        "dst_mode": dst_mode,
        "exact_rule": bool(exact_rule),
        "exact_rule_reason": exact_reason,
    }


# Backward-compatible helper name.
def dst_parameters_from_band(K_int: int, g: int = 1, dst_mode: str = "gcd") -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Backward-compatible wrapper for the old integer-spectrum helper.

    Semantics
    ---------
    - dst_mode='paper': use K_int modes, unit lattice step.
    - dst_mode='gcd'  : use integer lattice step c = g.
    """
    if K_int <= 0:
        return np.array([], dtype=float), np.array([], dtype=float), 0
    if dst_mode not in ("paper", "gcd"):
        raise ValueError("dst_mode must be 'paper' or 'gcd' in the backward-compatible wrapper.")

    if dst_mode == "paper":
        alpha, s = dst_I_weights(K_int)
        return alpha, s, int(K_int)

    c = max(1, int(g))
    K_modes = int(np.ceil(K_int / c))
    alpha, s = dst_I_weights(K_modes)
    coeffs = c * alpha
    shifts = s / c
    return coeffs.astype(float), shifts.astype(float), K_modes


# ---------------------------------------------------------------------
# State-vector simulator
# ---------------------------------------------------------------------

def apply_one_qubit_X(state: np.ndarray, n: int, q: int, beta: float) -> np.ndarray:
    """Apply exp(-i beta X) on qubit q."""
    c, s = np.cos(beta), -1j * np.sin(beta)
    U = np.array([[c, s], [s, c]], dtype=complex)
    psi = state.reshape([2] * n)
    psi = np.moveaxis(psi, q, 0)
    psi = (U @ psi.reshape(2, -1)).reshape([2] + list(psi.shape[1:]))
    psi = np.moveaxis(psi, 0, q)
    return psi.reshape(-1)


def apply_zz(state: np.ndarray, n: int, i: int, j: int, theta: float) -> np.ndarray:
    """Apply exp(-i theta Z_i Z_j)."""
    psi = state.reshape([2] * n)
    psi = np.moveaxis(psi, [i, j], [0, 1])
    e_m = np.exp(-1j * theta)
    e_p = np.exp(+1j * theta)
    psi[0, 0, ...] *= e_m
    psi[0, 1, ...] *= e_p
    psi[1, 0, ...] *= e_p
    psi[1, 1, ...] *= e_m
    psi = np.moveaxis(psi, [0, 1], [i, j])
    return psi.reshape(-1)


def expect_ZZ(state: np.ndarray, n: int, i: int, j: int) -> float:
    """Return <Z_i Z_j>."""
    psi = state.reshape([2] * n)
    psi = np.moveaxis(psi, [i, j], [0, 1])
    a00 = np.abs(psi[0, 0, ...]) ** 2
    a01 = np.abs(psi[0, 1, ...]) ** 2
    a10 = np.abs(psi[1, 0, ...]) ** 2
    a11 = np.abs(psi[1, 1, ...]) ** 2
    return float((a00 + a11 - a01 - a10).sum())


def qaoa_forward(
    G: nx.Graph,
    p: int,
    gammas: Sequence[float],
    betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    theta_overrides: Optional[Dict[Tuple[int, Edge], float]] = None,
    beta_gate_overrides: Optional[Dict[Tuple[int, int], float]] = None,
) -> np.ndarray:
    """
    State-vector simulation of QAOA.

    Parameters
    ----------
    theta_overrides:
        Override a specific cost-gate angle theta_{k,e} = gamma_k * w_e.
        Keys are (k, normalized_edge).
    beta_gate_overrides:
        Override a specific single-qubit mixer angle in layer k.
        Keys are (k, q) where q is the qubit index in the node-order used internally.
    """
    n = G.number_of_nodes()
    if n > MAX_QAOA_N:
        raise ValueError(
            f"State-vector simulator is for small n. Got n={n}, MAX_QAOA_N={MAX_QAOA_N}."
        )
    if len(gammas) != p or len(betas) != p:
        raise ValueError(f"Expected len(gammas)=len(betas)=p={p}.")

    nodes = list(G.nodes())
    node_to_idx = {v: i for i, v in enumerate(nodes)}
    E = edges_list(G)
    wdict = weights_on_graph(G, weights, default=1.0, preserve_type=False)

    state = np.ones(2**n, dtype=complex) / (2 ** (n / 2))

    for k in range(p):
        gamma_k = float(gammas[k])
        for e in E:
            u, v = e
            i, j = node_to_idx[u], node_to_idx[v]
            theta = gamma_k * float(wdict[e])
            if theta_overrides is not None and (k, e) in theta_overrides:
                theta = float(theta_overrides[(k, e)])
            state = apply_zz(state, n, i, j, theta)

        beta_k = float(betas[k])
        for q in range(n):
            angle = beta_k
            if beta_gate_overrides is not None and (k, q) in beta_gate_overrides:
                angle = float(beta_gate_overrides[(k, q)])
            state = apply_one_qubit_X(state, n, q, angle)

    return state


def expect_C(
    G: nx.Graph,
    state: np.ndarray,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> float:
    """Return <C> for C = sum_e w_e Z_i Z_j."""
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    node_to_idx = {v: i for i, v in enumerate(nodes)}
    E = edges_list(G)
    wdict = weights_on_graph(G, weights, default=1.0, preserve_type=False)

    val = 0.0
    for e in E:
        u, v = e
        i, j = node_to_idx[u], node_to_idx[v]
        val += float(wdict[e]) * expect_ZZ(state, n, i, j)
    return float(np.real_if_close(val))


def expect_F(
    G: nx.Graph,
    state: np.ndarray,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> float:
    """
    Energy density:
        F = <C> / N,   N = sum_e |w_e|  (or m in the unweighted case).
    """
    E = edges_list(G)
    wdict = weights_on_graph(G, weights, default=1.0, preserve_type=False)
    N = sum(abs(float(wdict[e])) for e in E) if E else 1.0
    return expect_C(G, state, weights=weights) / float(N)


# ---------------------------------------------------------------------
# Single-parameter slices
# ---------------------------------------------------------------------

def gamma_slice(
    G: nx.Graph,
    p: int,
    ell: int,
    gamma_var: float,
    base_gammas: Sequence[float],
    betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> float:
    gammas = list(base_gammas)
    gammas[ell] = float(gamma_var)
    st = qaoa_forward(G, p, gammas, betas, weights=weights)
    return expect_F(G, st, weights=weights)


def beta_slice(
    G: nx.Graph,
    p: int,
    ell: int,
    beta_var: float,
    gammas: Sequence[float],
    base_betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> float:
    betas = list(base_betas)
    betas[ell] = float(beta_var)
    st = qaoa_forward(G, p, gammas, betas, weights=weights)
    return expect_F(G, st, weights=weights)


def parameter_slice(
    G: nx.Graph,
    p: int,
    ell: int,
    value: float,
    base_gammas: Sequence[float],
    base_betas: Sequence[float],
    *,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> float:
    if param_type == "gamma":
        return gamma_slice(G, p, ell, value, base_gammas, base_betas, weights=weights)
    if param_type == "beta":
        return beta_slice(G, p, ell, value, base_gammas, base_betas, weights=weights)
    raise ValueError("param_type must be 'gamma' or 'beta'")


# ---------------------------------------------------------------------
# Gate-level PSR baselines
# ---------------------------------------------------------------------

def grad_psr_gatelevel(
    G: nx.Graph,
    p: int,
    ell: int,
    base_gammas: Sequence[float],
    betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> float:
    """
    Gate-level PSR for d/d gamma_ell of F.

    For U_e(theta) = exp(-i theta ZZ), the two-eigenvalue PSR is
        d_theta f = f(theta + pi/4) - f(theta - pi/4)
    and d_gamma = sum_e w_e * d_theta.
    """
    E = edges_list(G)
    wdict = weights_on_graph(G, weights, default=1.0, preserve_type=False)
    gammas = list(base_gammas)

    s = np.pi / 4.0
    grad = 0.0

    for e in E:
        theta0 = gammas[ell] * float(wdict[e])

        overrides = {(ell, e): theta0 + s}
        st_plus = qaoa_forward(G, p, gammas, betas, weights=weights, theta_overrides=overrides)
        f_plus = expect_F(G, st_plus, weights=weights)

        overrides = {(ell, e): theta0 - s}
        st_minus = qaoa_forward(G, p, gammas, betas, weights=weights, theta_overrides=overrides)
        f_minus = expect_F(G, st_minus, weights=weights)

        grad += float(wdict[e]) * (f_plus - f_minus)

    return float(grad)


def grad_psr_gatelevel_beta(
    G: nx.Graph,
    p: int,
    ell: int,
    gammas: Sequence[float],
    base_betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> float:
    """
    Gate-level PSR for d/d beta_ell of F.

    The mixer layer is a product of one-qubit gates exp(-i beta X),
    so the shared-parameter derivative is a sum over qubits.
    """
    n = G.number_of_nodes()
    betas = list(base_betas)
    s = np.pi / 4.0
    grad = 0.0

    for q in range(n):
        overrides = {(ell, q): betas[ell] + s}
        st_plus = qaoa_forward(G, p, gammas, betas, weights=weights, beta_gate_overrides=overrides)
        f_plus = expect_F(G, st_plus, weights=weights)

        overrides = {(ell, q): betas[ell] - s}
        st_minus = qaoa_forward(G, p, gammas, betas, weights=weights, beta_gate_overrides=overrides)
        f_minus = expect_F(G, st_minus, weights=weights)

        grad += (f_plus - f_minus)

    return float(grad)


def grad_psr_layer(
    G: nx.Graph,
    p: int,
    ell: int,
    base_gammas: Sequence[float],
    base_betas: Sequence[float],
    *,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> float:
    if param_type == "gamma":
        return grad_psr_gatelevel(G, p, ell, base_gammas, base_betas, weights=weights)
    if param_type == "beta":
        return grad_psr_gatelevel_beta(G, p, ell, base_gammas, base_betas, weights=weights)
    raise ValueError("param_type must be 'gamma' or 'beta'")


def grad_psr_all_gammas(
    G: nx.Graph,
    p: int,
    base_gammas: Sequence[float],
    betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> Tuple[np.ndarray, int]:
    grad = np.zeros(p, dtype=float)
    for ell in range(p):
        grad[ell] = grad_psr_gatelevel(G, p, ell, base_gammas, betas, weights=weights)
    total_settings = 2 * p * G.number_of_edges()
    return grad, int(total_settings)


def grad_psr_all_betas(
    G: nx.Graph,
    p: int,
    gammas: Sequence[float],
    base_betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> Tuple[np.ndarray, int]:
    grad = np.zeros(p, dtype=float)
    for ell in range(p):
        grad[ell] = grad_psr_gatelevel_beta(G, p, ell, gammas, base_betas, weights=weights)
    total_settings = 2 * p * G.number_of_nodes()
    return grad, int(total_settings)


def grad_psr_full(
    G: nx.Graph,
    p: int,
    gammas: Sequence[float],
    betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    g_gamma, s_gamma = grad_psr_all_gammas(G, p, gammas, betas, weights=weights)
    g_beta, s_beta = grad_psr_all_betas(G, p, gammas, betas, weights=weights)
    return g_gamma, g_beta, int(s_gamma + s_beta)


# ---------------------------------------------------------------------
# Layer-wise DST gradients
# ---------------------------------------------------------------------

def grad_dst_layer(
    G: nx.Graph,
    p: int,
    ell: int,
    base_gammas: Sequence[float],
    base_betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    param_type: str = "gamma",
    tol: float = 1e-12,
    max_denominator: int = 4096,
    known_lattice_step: Optional[float] = None,
) -> Tuple[float, Dict[str, object]]:
    """
    Generic layer-local DST gradient for gamma- or beta-slices.
    """
    info = bandwidth_bound(
        G,
        p,
        ell,
        param_type=param_type,
        weights=weights,
        tol=tol,
        max_denominator=max_denominator,
    )
    rule = dst_rule_from_bandinfo(
        info,
        dst_mode=dst_mode,
        exact=exact,
        known_lattice_step=known_lattice_step,
    )

    K_modes = int(rule["K_modes"])
    if K_modes == 0:
        return 0.0, {**info, **rule}

    coeffs = np.asarray(rule["coeffs"], dtype=float)
    shifts = np.asarray(rule["shifts"], dtype=float)

    x0 = float(base_gammas[ell]) if param_type == "gamma" else float(base_betas[ell])

    total = 0.0
    for ak, sk in zip(coeffs, shifts):
        f_p = parameter_slice(
            G,
            p,
            ell,
            x0 + sk,
            base_gammas,
            base_betas,
            param_type=param_type,
            weights=weights,
        )
        f_m = parameter_slice(
            G,
            p,
            ell,
            x0 - sk,
            base_gammas,
            base_betas,
            param_type=param_type,
            weights=weights,
        )
        total += ak * (f_p - f_m)

    return float(total), {**info, **rule}


def precompute_dst_rules_all_layers(
    G: nx.Graph,
    p: int,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    param_type: str = "gamma",
    tol: float = 1e-12,
    max_denominator: int = 4096,
) -> List[Dict[str, object]]:
    rules: List[Dict[str, object]] = []
    for ell in range(p):
        info = bandwidth_bound(
            G,
            p,
            ell,
            param_type=param_type,
            weights=weights,
            tol=tol,
            max_denominator=max_denominator,
        )
        rule = dst_rule_from_bandinfo(info, dst_mode=dst_mode, exact=exact)
        rules.append(
            {
                "ell": ell,
                "coeffs": np.asarray(rule["coeffs"], dtype=float),
                "shifts": np.asarray(rule["shifts"], dtype=float),
                "K_modes": int(rule["K_modes"]),
                "info": {**info, **rule},
            }
        )
    return rules


def grad_dst_all_layers(
    G: nx.Graph,
    p: int,
    base_gammas: Sequence[float],
    base_betas: Sequence[float],
    *,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    param_type: str = "gamma",
    tol: float = 1e-12,
    max_denominator: int = 4096,
    rules: Optional[List[Dict[str, object]]] = None,
) -> Tuple[np.ndarray, int, List[Dict[str, object]]]:
    if rules is None:
        rules = precompute_dst_rules_all_layers(
            G,
            p,
            weights=weights,
            dst_mode=dst_mode,
            exact=exact,
            param_type=param_type,
            tol=tol,
            max_denominator=max_denominator,
        )

    grad = np.zeros(p, dtype=float)
    total_K = 0
    infos: List[Dict[str, object]] = []

    for item in rules:
        ell = int(item["ell"])
        coeffs = np.asarray(item["coeffs"], dtype=float)
        shifts = np.asarray(item["shifts"], dtype=float)
        K_modes = int(item["K_modes"])
        info = dict(item["info"])  # shallow copy

        total_K += K_modes
        infos.append(info)

        if K_modes == 0:
            grad[ell] = 0.0
            continue

        x0 = float(base_gammas[ell]) if param_type == "gamma" else float(base_betas[ell])

        acc = 0.0
        for ak, sk in zip(coeffs, shifts):
            f_p = parameter_slice(
                G,
                p,
                ell,
                x0 + sk,
                base_gammas,
                base_betas,
                param_type=param_type,
                weights=weights,
            )
            f_m = parameter_slice(
                G,
                p,
                ell,
                x0 - sk,
                base_gammas,
                base_betas,
                param_type=param_type,
                weights=weights,
            )
            acc += ak * (f_p - f_m)

        grad[ell] = float(acc)

    total_settings = 2 * int(total_K)
    return grad, total_settings, infos


def grad_dst_all_gammas(
    G: nx.Graph,
    p: int,
    base_gammas: Sequence[float],
    betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    tol: float = 1e-12,
    max_denominator: int = 4096,
    rules: Optional[List[Dict[str, object]]] = None,
) -> Tuple[np.ndarray, int, List[Dict[str, object]]]:
    return grad_dst_all_layers(
        G,
        p,
        base_gammas,
        betas,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        param_type="gamma",
        tol=tol,
        max_denominator=max_denominator,
        rules=rules,
    )


def grad_dst_all_betas(
    G: nx.Graph,
    p: int,
    gammas: Sequence[float],
    base_betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    tol: float = 1e-12,
    max_denominator: int = 4096,
    rules: Optional[List[Dict[str, object]]] = None,
) -> Tuple[np.ndarray, int, List[Dict[str, object]]]:
    return grad_dst_all_layers(
        G,
        p,
        gammas,
        base_betas,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        param_type="beta",
        tol=tol,
        max_denominator=max_denominator,
        rules=rules,
    )


def grad_dst_full(
    G: nx.Graph,
    p: int,
    gammas: Sequence[float],
    betas: Sequence[float],
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    tol: float = 1e-12,
    max_denominator: int = 4096,
    gamma_rules: Optional[List[Dict[str, object]]] = None,
    beta_rules: Optional[List[Dict[str, object]]] = None,
) -> Tuple[np.ndarray, np.ndarray, int, Dict[str, object]]:
    g_gamma, s_gamma, info_gamma = grad_dst_all_gammas(
        G,
        p,
        gammas,
        betas,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        tol=tol,
        max_denominator=max_denominator,
        rules=gamma_rules,
    )
    g_beta, s_beta, info_beta = grad_dst_all_betas(
        G,
        p,
        gammas,
        betas,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        tol=tol,
        max_denominator=max_denominator,
        rules=beta_rules,
    )
    meta = {
        "gamma_infos": info_gamma,
        "beta_infos": info_beta,
    }
    return g_gamma, g_beta, int(s_gamma + s_beta), meta


def sample_random_qaoa_angles(
    p: int,
    *,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    low: float = -0.8,
    high: float = 0.8,
) -> Tuple[List[float], List[float]]:
    """
    Draw one reproducible QAOA parameter instance.

    Provide either `seed` or an explicit RNG. This helper is used to keep
    fixed-instance variance scans honest across different shot budgets.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    gammas = [float(rng.uniform(low, high)) for _ in range(p)]
    betas = [float(rng.uniform(low, high)) for _ in range(p)]
    return gammas, betas


# ---------------------------------------------------------------------
# Exactness experiments
# ---------------------------------------------------------------------

def experiment_equivalence_all_layers(
    G: nx.Graph,
    p: int = 3,
    trials: int = 5,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    param_type: str = "gamma",
    seed: int = 1234,
    tol: float = 1e-12,
    verbose: bool = True,
) -> float:
    """
    Compare gate-level PSR and layer-wise DST for all layers in one parameter sector.
    """
    rng = np.random.default_rng(seed)
    gammas = [float(rng.uniform(-0.8, 0.8)) for _ in range(p)]
    betas = [float(rng.uniform(-0.8, 0.8)) for _ in range(p)]

    rules = precompute_dst_rules_all_layers(
        G,
        p,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        param_type=param_type,
        tol=tol,
    )

    if param_type == "gamma":
        psr_settings_all = 2 * p * G.number_of_edges()
    else:
        psr_settings_all = 2 * p * G.number_of_nodes()

    dst_settings_all = 2 * sum(item["K_modes"] for item in rules)

    if verbose:
        print(f"\n=== [Equivalence ALL {param_type}] |V|={G.number_of_nodes()}, |E|={G.number_of_edges()}, p={p}")
        print(f"    N_settings(all {param_type}): PSR={psr_settings_all}, DST({dst_mode})={dst_settings_all}")
        Ks = [int(item["K_modes"]) for item in rules]
        print(f"    per-layer K_modes = {Ks}")

    max_err = 0.0
    for t in range(trials):
        gammas = [float(rng.uniform(-1.0, 1.0)) for _ in range(p)]
        betas = [float(rng.uniform(-1.0, 1.0)) for _ in range(p)]

        if param_type == "gamma":
            g_psr, _ = grad_psr_all_gammas(G, p, gammas, betas, weights=weights)
            g_dst, _, _ = grad_dst_all_gammas(
                G,
                p,
                gammas,
                betas,
                weights=weights,
                dst_mode=dst_mode,
                exact=exact,
                tol=tol,
                rules=rules,
            )
        else:
            g_psr, _ = grad_psr_all_betas(G, p, gammas, betas, weights=weights)
            g_dst, _, _ = grad_dst_all_betas(
                G,
                p,
                gammas,
                betas,
                weights=weights,
                dst_mode=dst_mode,
                exact=exact,
                tol=tol,
                rules=rules,
            )

        err_vec = np.abs(g_psr - g_dst)
        err = float(np.max(err_vec))
        mean_err = float(np.mean(err_vec))
        max_err = max(max_err, err)

        if verbose:
            print(f"  trial {t:02d}: max|Δ|={err:.3e}, mean|Δ|={mean_err:.3e}")

    if verbose:
        print(f" -> max over trials of max-layer error = {max_err:.3e}")

    return max_err


def experiment_equivalence_full_gradient(
    G: nx.Graph,
    p: int = 3,
    trials: int = 5,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    seed: int = 1234,
    tol: float = 1e-12,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Compare the full concatenated gradient (gamma and beta together) between gate-level PSR and DST.
    """
    rng = np.random.default_rng(seed)

    gamma_rules = precompute_dst_rules_all_layers(
        G,
        p,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        param_type="gamma",
        tol=tol,
    )
    beta_rules = precompute_dst_rules_all_layers(
        G,
        p,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        param_type="beta",
        tol=tol,
    )

    psr_settings = 2 * p * (G.number_of_edges() + G.number_of_nodes())
    dst_settings = 2 * (
        sum(int(item["K_modes"]) for item in gamma_rules)
        + sum(int(item["K_modes"]) for item in beta_rules)
    )

    if verbose:
        print(f"\n=== [Equivalence FULL gradient] |V|={G.number_of_nodes()}, |E|={G.number_of_edges()}, p={p}")
        print(f"    N_settings(full grad): PSR={psr_settings}, DST({dst_mode})={dst_settings}")
        print(f"    gamma K_modes = {[int(item['K_modes']) for item in gamma_rules]}")
        print(f"    beta  K_modes = {[int(item['K_modes']) for item in beta_rules]}")

    max_err_gamma = 0.0
    max_err_beta = 0.0
    max_err_full = 0.0

    for t in range(trials):
        gammas = [float(rng.uniform(-1.0, 1.0)) for _ in range(p)]
        betas = [float(rng.uniform(-1.0, 1.0)) for _ in range(p)]

        g_psr_gamma, g_psr_beta, _ = grad_psr_full(G, p, gammas, betas, weights=weights)
        g_dst_gamma, g_dst_beta, _, _ = grad_dst_full(
            G,
            p,
            gammas,
            betas,
            weights=weights,
            dst_mode=dst_mode,
            exact=exact,
            tol=tol,
            gamma_rules=gamma_rules,
            beta_rules=beta_rules,
        )

        err_gamma = float(np.max(np.abs(g_psr_gamma - g_dst_gamma)))
        err_beta = float(np.max(np.abs(g_psr_beta - g_dst_beta)))
        err_full = float(np.max(np.abs(np.concatenate([g_psr_gamma - g_dst_gamma, g_psr_beta - g_dst_beta]))))

        max_err_gamma = max(max_err_gamma, err_gamma)
        max_err_beta = max(max_err_beta, err_beta)
        max_err_full = max(max_err_full, err_full)

        if verbose:
            print(f"  trial {t:02d}: max|Δ_gamma|={err_gamma:.3e}, max|Δ_beta|={err_beta:.3e}, max|Δ_full|={err_full:.3e}")

    if verbose:
        print(f" -> overall max|Δ_full| = {max_err_full:.3e}")

    return {
        "max_err_gamma": max_err_gamma,
        "max_err_beta": max_err_beta,
        "max_err_full": max_err_full,
    }


# ---------------------------------------------------------------------
# Frequency-support checks
# ---------------------------------------------------------------------

def spectrum_check_slice(
    G: nx.Graph,
    p: int = 3,
    ell: int = 1,
    *,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    seed: int = 1234,
    oversample: int = 4,
    tol: float = 1e-12,
    max_denominator: int = 4096,
    threshold: float = 1e-12,
) -> Dict[str, object]:
    """
    Check the spectrum of a single slice via FFT on the correct fundamental period.

    For a rational lattice step c, the slice is periodic with period T = 2*pi/c.
    Sampling over this period makes the DFT bins correspond to integer mode indices nu,
    with physical frequencies omega = c * nu.

    Reports:
    - out-of-band energy ratio relative to the geometry bound
    - actual max occupied physical frequency
    - actual max occupied index
    """
    rng = np.random.default_rng(seed)
    base_gammas = [float(rng.uniform(-0.8, 0.8)) for _ in range(p)]
    base_betas = [float(rng.uniform(-0.8, 0.8)) for _ in range(p)]

    info = bandwidth_bound(
        G,
        p,
        ell,
        param_type=param_type,
        weights=weights,
        tol=tol,
        max_denominator=max_denominator,
    )
    rule = dst_rule_from_bandinfo(info, dst_mode=dst_mode, exact=False)

    c = float(rule["lattice_step"])
    K_w = float(info["K_w"])

    # Fundamental period T = 2*pi / c.
    T = 2 * np.pi / c
    K_idx_bound = int(np.ceil(K_w / c - 1e-12))
    M0 = max(64, oversample * (2 * K_idx_bound + 1))
    M = 1 << int(np.ceil(np.log2(M0)))

    x_grid = T * np.arange(M) / M
    y = np.array(
        [
            parameter_slice(
                G,
                p,
                ell,
                x,
                base_gammas,
                base_betas,
                param_type=param_type,
                weights=weights,
            )
            for x in x_grid
        ],
        dtype=float,
    )
    Y = np.fft.fft(y) / M

    k = np.arange(M)
    nu = np.where(k <= M // 2, k, k - M)
    omega = c * nu
    power = np.abs(Y) ** 2
    E_total = float(power.sum()) if power.size else 0.0

    outband = np.abs(omega) > (K_w + 1e-10)
    ratio_outband = float(power[outband].sum() / E_total) if E_total > 0 else 0.0

    occupied = power > (threshold * max(1.0, float(power.max())))
    max_idx_actual = int(np.max(np.abs(nu[occupied]))) if np.any(occupied) else 0
    max_omega_actual = float(np.max(np.abs(omega[occupied]))) if np.any(occupied) else 0.0

    print(f"\n=== [Spectrum {param_type}] p={p}, ell={ell}, M={M}, dst_mode={dst_mode}")
    print(f"    lattice_step c = {c:.12g}, fundamental period T = {T:.12g}")
    print(f"    K_w={K_w:.6g}, K_idx_bound={K_idx_bound}, actual max |nu|={max_idx_actual}, actual max |omega|={max_omega_actual:.6g}")
    print(f"    out-of-band energy ratio = {ratio_outband:.3e}")

    return {
        "param_type": param_type,
        "M": M,
        "T": T,
        "K_w": K_w,
        "K_idx_bound": K_idx_bound,
        "lattice_step": c,
        "ratio_outband": ratio_outband,
        "max_idx_actual": max_idx_actual,
        "max_omega_actual": max_omega_actual,
        "info": info,
        "rule": rule,
    }


# Backward-compatible gamma-side alias.
def spectrum_check_fslice(
    G: nx.Graph,
    p: int = 3,
    ell: int = 1,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    seed: int = 1234,
    oversample: int = 4,
    tol: float = 1e-12,
) -> Dict[str, object]:
    return spectrum_check_slice(
        G,
        p=p,
        ell=ell,
        param_type="gamma",
        weights=weights,
        seed=seed,
        oversample=oversample,
        tol=tol,
    )


# ---------------------------------------------------------------------
# Shot-noise model and variance experiments
# ---------------------------------------------------------------------

def noisy_eval(f_clean: float, M: int, sigma: float = 1.0, rng: Optional[np.random.Generator] = None) -> float:
    rng = np.random.default_rng() if rng is None else rng
    return float(f_clean + rng.normal(0.0, sigma / np.sqrt(max(1, M))))


def variance_experiment(
    G: nx.Graph,
    p: int = 3,
    ell: int = 1,
    *,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    total_shots: int = 20000,
    repeats: int = 200,
    sigma: float = 1.0,
    seed: int = 1234,
    tol: float = 1e-12,
    max_denominator: int = 4096,
    base_gammas: Optional[Sequence[float]] = None,
    base_betas: Optional[Sequence[float]] = None,
) -> Optional[Dict[str, object]]:
    """
    Monte-Carlo shot-noise test for one layer and one parameter sector.

    If `base_gammas` and `base_betas` are provided, the experiment is run on a
    fixed QAOA instance. This is the right control when scanning shot budgets.
    """
    if base_gammas is None or base_betas is None:
        base_gammas, base_betas = sample_random_qaoa_angles(p, seed=seed, low=-0.8, high=0.8)
        fixed_instance = False
    else:
        if len(base_gammas) != p or len(base_betas) != p:
            raise ValueError("base_gammas and base_betas must both have length p")
        base_gammas = [float(x) for x in base_gammas]
        base_betas = [float(x) for x in base_betas]
        fixed_instance = True

    rng_noise = np.random.default_rng(seed + 104729)

    g_true = grad_psr_layer(
        G,
        p,
        ell,
        base_gammas,
        base_betas,
        param_type=param_type,
        weights=weights,
    )

    info = bandwidth_bound(
        G,
        p,
        ell,
        param_type=param_type,
        weights=weights,
        tol=tol,
        max_denominator=max_denominator,
    )
    rule = dst_rule_from_bandinfo(info, dst_mode=dst_mode, exact=exact)

    coeffs = np.asarray(rule["coeffs"], dtype=float)
    shifts = np.asarray(rule["shifts"], dtype=float)
    K_modes = int(rule["K_modes"])

    if K_modes == 0:
        print("\n=== [Variance] K_modes=0, the gradient is identically zero; skipping.")
        return None

    # Homogeneous-noise near-optimal allocation: symmetric and proportional to |alpha_k|.
    weights_alpha = np.abs(coeffs)
    weights_alpha = weights_alpha / max(1e-12, weights_alpha.sum())

    M_plus = np.maximum(1, np.floor(0.5 * total_shots * weights_alpha)).astype(int)
    M_minus = np.maximum(1, np.floor(0.5 * total_shots * weights_alpha)).astype(int)

    x0 = float(base_gammas[ell]) if param_type == "gamma" else float(base_betas[ell])

    samples = []
    for _ in range(repeats):
        est = 0.0
        for ak, sk, Mp, Mm in zip(coeffs, shifts, M_plus, M_minus):
            f_p = parameter_slice(
                G,
                p,
                ell,
                x0 + sk,
                base_gammas,
                base_betas,
                param_type=param_type,
                weights=weights,
            )
            f_m = parameter_slice(
                G,
                p,
                ell,
                x0 - sk,
                base_gammas,
                base_betas,
                param_type=param_type,
                weights=weights,
            )
            f_p_hat = noisy_eval(f_p, M=int(Mp), sigma=sigma, rng=rng_noise)
            f_m_hat = noisy_eval(f_m, M=int(Mm), sigma=sigma, rng=rng_noise)
            est += ak * (f_p_hat - f_m_hat)
        samples.append(est)

    samples = np.array(samples, dtype=float)
    mean_est = float(np.mean(samples))
    var_est = float(np.var(samples, ddof=1))
    rmse_est = float(np.sqrt(np.mean((samples - g_true) ** 2)))
    bias = float(mean_est - g_true)

    var_pred = float(np.sum((coeffs ** 2) * (sigma**2 / M_plus + sigma**2 / M_minus)))

    print(f"\n=== [Variance {param_type}] |V|={G.number_of_nodes()}, |E|={G.number_of_edges()}, p={p}, ell={ell}, dst_mode={dst_mode}")
    print(f"    fixed_instance={fixed_instance}, K_modes={K_modes}, N_settings=2K_modes={2*K_modes}")
    print(f"    total_shots={total_shots}, repeats={repeats}, sigma={sigma}")
    print(f"    true grad (PSR) = {g_true:+.6e}")
    print(f"    empirical mean  = {mean_est:+.6e}, var = {var_est:.3e}, rmse = {rmse_est:.3e}, bias = {bias:+.2e}")
    print(f"    predicted var (homogeneous approx) ~ {var_pred:.3e}")

    return {
        "param_type": param_type,
        "g_true": g_true,
        "mean": mean_est,
        "var": var_est,
        "rmse": rmse_est,
        "bias": bias,
        "var_pred": var_pred,
        "info": info,
        "rule": rule,
        "K_modes": K_modes,
        "base_gammas": list(base_gammas),
        "base_betas": list(base_betas),
        "fixed_instance": fixed_instance,
        "M_plus": M_plus.astype(int),
        "M_minus": M_minus.astype(int),
    }



def variance_scaling_curve(
    G: nx.Graph,
    p: int = 3,
    ell: int = 1,
    *,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    shot_budgets: Sequence[int] = (2000, 4000, 8000, 16000, 32000),
    repeats: int = 150,
    sigma: float = 1.0,
    seed: int = 1234,
    tol: float = 1e-12,
    fixed_instance: bool = True,
    base_gammas: Optional[Sequence[float]] = None,
    base_betas: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """
    Empirical RMSE-vs-shot-budget experiment for one slice.

    By default this is a fixed-instance scan: the same QAOA parameters are used
    at every shot budget, so the reference gradient is constant across the curve.
    Set fixed_instance=False to recover the older per-budget resampling behavior.
    """
    budgets = list(shot_budgets)

    if fixed_instance:
        if base_gammas is None or base_betas is None:
            base_gammas, base_betas = sample_random_qaoa_angles(p, seed=seed, low=-0.8, high=0.8)
        else:
            if len(base_gammas) != p or len(base_betas) != p:
                raise ValueError("base_gammas and base_betas must both have length p")
            base_gammas = [float(x) for x in base_gammas]
            base_betas = [float(x) for x in base_betas]
    else:
        base_gammas = None
        base_betas = None

    rows = []
    g_true_values: List[float] = []
    for idx, Mtot in enumerate(budgets):
        out = variance_experiment(
            G,
            p=p,
            ell=ell,
            param_type=param_type,
            weights=weights,
            dst_mode=dst_mode,
            exact=exact,
            total_shots=int(Mtot),
            repeats=repeats,
            sigma=sigma,
            seed=seed + 17 * idx,
            tol=tol,
            base_gammas=base_gammas,
            base_betas=base_betas,
        )
        if out is None:
            continue
        rows.append((int(Mtot), float(out["rmse"]), float(np.sqrt(out["var_pred"]))))
        g_true_values.append(float(out["g_true"]))

    arr = np.array(rows, dtype=float)
    g_true_arr = np.array(g_true_values, dtype=float)
    g_true_reference = float(g_true_arr[0]) if g_true_arr.size else 0.0

    result = {
        "param_type": param_type,
        "shot_budgets": arr[:, 0] if arr.size else np.array([]),
        "rmse_empirical": arr[:, 1] if arr.size else np.array([]),
        "rmse_predicted": arr[:, 2] if arr.size else np.array([]),
        "g_true_values": g_true_arr,
        "g_true_reference": g_true_reference,
        "fixed_instance": bool(fixed_instance),
        "base_gammas": list(base_gammas) if base_gammas is not None else None,
        "base_betas": list(base_betas) if base_betas is not None else None,
    }
    return result



def plot_variance_scaling_curve(
    curve: Dict[str, object],
    filename: Optional[str] = None,
    show_reference_slope: bool = True,
) -> None:
    x = np.asarray(curve["shot_budgets"], dtype=float)
    y_emp = np.asarray(curve["rmse_empirical"], dtype=float)
    y_pred = np.asarray(curve["rmse_predicted"], dtype=float)
    param_type = str(curve.get("param_type", "gamma"))
    fixed_instance = bool(curve.get("fixed_instance", False))

    plt.figure(figsize=(5.6, 4.0))
    plt.loglog(x, y_emp, "o-", label="Empirical RMSE")
    plt.loglog(x, y_pred, "s--", label="Predicted RMSE")

    if show_reference_slope and x.size:
        ref_anchor = y_pred[0] if y_pred.size else y_emp[0]
        ref = ref_anchor * np.sqrt(x[0] / x)
        plt.loglog(x, ref, ":", linewidth=2.0, label=r"$\propto M_{\mathrm{tot}}^{-1/2}$")

    plt.xlabel(r"Total shots $M_{\mathrm{tot}}$")
    plt.ylabel("RMSE")
    title_suffix = "fixed instance" if fixed_instance else "resampled instances"
    plt.title(f"Variance scaling ({param_type}-slice, {title_suffix})")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()

    if filename is not None:
        plt.savefig(filename, bbox_inches="tight")
        print(f"[Saved] {filename}")
    plt.show()


# ---------------------------------------------------------------------
# Scaling analysis: per-component, all gamma, all beta, full gradient
# ---------------------------------------------------------------------

def scaling_cost_single_component(
    G: nx.Graph,
    p: int,
    ell: int,
    *,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    tol: float = 1e-12,
) -> Tuple[int, int, Dict[str, object]]:
    """
    Settings count for a single gradient component at layer ell.
    """
    if param_type == "gamma":
        psr_settings = 2 * G.number_of_edges()
    elif param_type == "beta":
        psr_settings = 2 * G.number_of_nodes()
    else:
        raise ValueError("param_type must be 'gamma' or 'beta'")

    info = bandwidth_bound(G, p, ell, param_type=param_type, weights=weights, tol=tol)
    rule = dst_rule_from_bandinfo(info, dst_mode=dst_mode, exact=exact)
    dst_settings = 2 * int(rule["K_modes"])
    return int(psr_settings), int(dst_settings), {**info, **rule}


def scaling_costs_all_gammas(
    G: nx.Graph,
    p: int,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    tol: float = 1e-12,
) -> Tuple[int, int, List[Dict[str, object]]]:
    m = G.number_of_edges()
    psr_settings = 2 * p * m

    rules = precompute_dst_rules_all_layers(
        G,
        p,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        param_type="gamma",
        tol=tol,
    )
    total_K = sum(int(item["K_modes"]) for item in rules)
    dst_settings = 2 * int(total_K)
    infos = [item["info"] for item in rules]
    return int(psr_settings), int(dst_settings), infos


def scaling_costs_all_betas(
    G: nx.Graph,
    p: int,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    tol: float = 1e-12,
) -> Tuple[int, int, List[Dict[str, object]]]:
    n = G.number_of_nodes()
    psr_settings = 2 * p * n

    rules = precompute_dst_rules_all_layers(
        G,
        p,
        weights=weights,
        dst_mode=dst_mode,
        exact=exact,
        param_type="beta",
        tol=tol,
    )
    total_K = sum(int(item["K_modes"]) for item in rules)
    dst_settings = 2 * int(total_K)
    infos = [item["info"] for item in rules]
    return int(psr_settings), int(dst_settings), infos


def scaling_costs_full_gradient(
    G: nx.Graph,
    p: int,
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    tol: float = 1e-12,
) -> Tuple[int, int, Dict[str, List[Dict[str, object]]]]:
    psr_gamma, dst_gamma, infos_gamma = scaling_costs_all_gammas(
        G, p, weights=weights, dst_mode=dst_mode, exact=exact, tol=tol
    )
    psr_beta, dst_beta, infos_beta = scaling_costs_all_betas(
        G, p, weights=weights, dst_mode=dst_mode, exact=exact, tol=tol
    )
    return int(psr_gamma + psr_beta), int(dst_gamma + dst_beta), {
        "gamma_infos": infos_gamma,
        "beta_infos": infos_beta,
    }


def run_scaling_analysis(
    p: int = 10,
    n_list: Optional[Sequence[int]] = None,
    *,
    reg_trials: int = 8,
    d_reg: int = 3,
    dst_mode: str = "auto",
    exact: bool = True,
    metric: str = "all_gamma",
    representative_ell: Optional[int] = None,
    seed: int = 1234,
    show: bool = True,
    save_prefix: Optional[str] = None,
) -> Dict[str, Dict[str, List[float]]]:
    """
    Scaling plot driven only by the geometry bounds (no state-vector simulation).

    metric:
    - "single_gamma"
    - "single_beta"
    - "all_gamma"
    - "all_beta"
    - "full_gradient"
    """
    rng = np.random.default_rng(seed)

    if n_list is None:
        n_list = [20, 40, 80, 160, 320, 640, 1000, 2000, 5000, 10000]

    if metric not in {"single_gamma", "single_beta", "all_gamma", "all_beta", "full_gradient"}:
        raise ValueError("Unknown metric")

    if representative_ell is None:
        representative_ell = max(0, min(p - 1, p // 2))

    results = {
        "1D Chain": {"x": [], "psr": [], "dst": []},
        "2D Grid": {"x": [], "psr": [], "dst": []},
        "Random d-regular": {"x": [], "psr": [], "dst": []},
    }

    def _evaluate_metric(G: nx.Graph) -> Tuple[int, int]:
        if metric == "single_gamma":
            psr_s, dst_s, _ = scaling_cost_single_component(
                G, p, representative_ell, param_type="gamma", dst_mode=dst_mode, exact=exact
            )
        elif metric == "single_beta":
            psr_s, dst_s, _ = scaling_cost_single_component(
                G, p, representative_ell, param_type="beta", dst_mode=dst_mode, exact=exact
            )
        elif metric == "all_gamma":
            psr_s, dst_s, _ = scaling_costs_all_gammas(G, p, dst_mode=dst_mode, exact=exact)
        elif metric == "all_beta":
            psr_s, dst_s, _ = scaling_costs_all_betas(G, p, dst_mode=dst_mode, exact=exact)
        else:
            psr_s, dst_s, _ = scaling_costs_full_gradient(G, p, dst_mode=dst_mode, exact=exact)
        return int(psr_s), int(dst_s)

    for n in n_list:
        G = nx.path_graph(int(n))
        m = G.number_of_edges()
        psr_s, dst_s = _evaluate_metric(G)
        results["1D Chain"]["x"].append(m)
        results["1D Chain"]["psr"].append(psr_s)
        results["1D Chain"]["dst"].append(dst_s)

        side = int(np.sqrt(n))
        side = max(2, side)
        G = nx.grid_2d_graph(side, side)
        m = G.number_of_edges()
        psr_s, dst_s = _evaluate_metric(G)
        results["2D Grid"]["x"].append(m)
        results["2D Grid"]["psr"].append(psr_s)
        results["2D Grid"]["dst"].append(dst_s)

        ms, psrs, dsts = [], [], []
        valid = 0
        n_rr = int(n) if (int(n) * d_reg) % 2 == 0 else (int(n) + 1)

        while valid < reg_trials:
            seed_rr = int(rng.integers(0, 10**9))
            try:
                G_rr = build_random_regular_graph(n_rr, d=d_reg, seed=seed_rr, ensure_connected=True)
            except Exception:
                continue
            m = G_rr.number_of_edges()
            psr_s, dst_s = _evaluate_metric(G_rr)
            ms.append(m)
            psrs.append(psr_s)
            dsts.append(dst_s)
            valid += 1

        results["Random d-regular"]["x"].append(float(np.mean(ms)))
        results["Random d-regular"]["psr"].append(float(np.mean(psrs)))
        results["Random d-regular"]["dst"].append(float(np.mean(dsts)))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    families = ["1D Chain", "2D Grid", "Random d-regular"]

    metric_label = {
        "single_gamma": "single $\\partial_{\\gamma_\\ell}F$",
        "single_beta": "single $\\partial_{\\beta_\\ell}F$",
        "all_gamma": "full $\\nabla_\\gamma F$",
        "all_beta": "full $\\nabla_\\beta F$",
        "full_gradient": "full $(\\nabla_\\gamma F, \\nabla_\\beta F)$",
    }[metric]

    for ax, name in zip(axes, families):
        x = np.array(results[name]["x"], dtype=float)
        y_psr = np.array(results[name]["psr"], dtype=float)
        y_dst = np.array(results[name]["dst"], dtype=float)

        ax.loglog(x, y_psr, "o-", label="Standard PSR")
        ax.loglog(x, y_dst, "s-", label=f"Causal DST ({dst_mode})")
        ax.set_xlabel("|E| (number of edges)")
        title = name if name != "Random d-regular" else f"Random {d_reg}-regular"
        ax.set_title(title)
        ax.grid(True, which="both", ls=":")

    axes[0].set_ylabel("Circuit settings")
    axes[0].legend(loc="upper left")
    fig.suptitle(f"Scaling for {metric_label} (p={p}, dst_mode={dst_mode})", y=1.02)
    fig.tight_layout()

    if save_prefix is not None:
        out = f"{save_prefix}_{metric}.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[Saved] {out}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return results


# Backward-compatible alias.
def run_scaling_analysis_all_gammas(
    p: int = 10,
    n_list: Optional[Sequence[int]] = None,
    reg_trials: int = 8,
    d_reg: int = 3,
    dst_mode: str = "auto",
    seed: int = 1234,
    show: bool = True,
    save_prefix: Optional[str] = None,
) -> Dict[str, Dict[str, List[float]]]:
    return run_scaling_analysis(
        p=p,
        n_list=n_list,
        reg_trials=reg_trials,
        d_reg=d_reg,
        dst_mode=dst_mode,
        metric="all_gamma",
        seed=seed,
        show=show,
        save_prefix=save_prefix,
    )


# ---------------------------------------------------------------------
# Cache-ready exactness data and plotting
# ---------------------------------------------------------------------

def compute_equiv_data(
    G: nx.Graph,
    p: int = 3,
    ell: int = 1,
    *,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    exact: bool = True,
    trials: int = 80,
    seed: int = 1234,
    gamma_range: Tuple[float, float] = (-np.pi, np.pi),
    beta_range: Tuple[float, float] = (-np.pi, np.pi),
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)

    base_betas = [float(rng.uniform(beta_range[0], beta_range[1])) for _ in range(p)]
    base_gammas = [float(rng.uniform(gamma_range[0], gamma_range[1])) for _ in range(p)]

    xs, ys, param_sets = [], [], []
    info_last = None

    for _ in range(trials):
        gammas = [float(rng.uniform(gamma_range[0], gamma_range[1])) for _ in range(p)]
        betas = [float(rng.uniform(beta_range[0], beta_range[1])) for _ in range(p)]

        if param_type == "gamma":
            y_psr = grad_psr_gatelevel(G, p, ell, gammas, betas, weights=weights)
        else:
            y_psr = grad_psr_gatelevel_beta(G, p, ell, gammas, betas, weights=weights)

        y_dst, info = grad_dst_layer(
            G,
            p,
            ell,
            gammas,
            betas,
            weights=weights,
            dst_mode=dst_mode,
            exact=exact,
            param_type=param_type,
        )

        xs.append(y_psr)
        ys.append(y_dst)
        param_sets.append({"gammas": gammas, "betas": betas})
        info_last = info

    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    delta = y - x

    return {
        "param_type": param_type,
        "p": p,
        "ell": ell,
        "dst_mode": dst_mode,
        "trials": trials,
        "seed": seed,
        "gamma_range": gamma_range,
        "beta_range": beta_range,
        "samples": param_sets,
        "psr": x,
        "dst": y,
        "delta": delta,
        "max_abs": float(np.max(np.abs(delta))),
        "mean_abs": float(np.mean(np.abs(delta))),
        "info_last": info_last,
        "base_gammas": base_gammas,
        "base_betas": base_betas,
    }


def plot_equiv_scatter(
    data: Dict[str, object],
    *,
    filename: Optional[str] = None,
    normalize: bool = True,
    method: str = "maxabs",
    box_pad: float = 0.05,
) -> None:
    """
    Scatter plot for PSR vs DST exactness.

    Fix:
    - The axis label now states "normalized by s_norm" instead of using a misleading /s notation.
    """
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 18,
        "axes.labelsize": 22,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "axes.linewidth": 1.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 1.8,
        "ytick.major.width": 1.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    x_raw = np.array(data["psr"], dtype=float)
    y_raw = np.array(data["dst"], dtype=float)
    max_dev = float(np.max(np.abs(x_raw - y_raw)))
    param_type = str(data.get("param_type", "gamma"))

    if normalize:
        a = np.concatenate([np.abs(x_raw), np.abs(y_raw)])
        if method == "maxabs":
            s_norm = float(np.max(a))
        elif method == "p95":
            s_norm = float(np.percentile(a, 95))
        else:
            raise ValueError("method must be 'maxabs' or 'p95'")
        s_norm = max(s_norm, 1e-12)
        x = x_raw / s_norm
        y = y_raw / s_norm
        xlabel = rf"Gate-level PSR {param_type}-gradient / $s_{{\mathrm{{norm}}}}$"
        ylabel = rf"Layer-wise DST {param_type}-gradient / $s_{{\mathrm{{norm}}}}$"
    else:
        s_norm = 1.0
        x = x_raw.copy()
        y = y_raw.copy()
        if param_type == "gamma":
            derivative_label = r"$\partial_{\gamma_\ell}F$"
        elif param_type == "beta":
            derivative_label = r"$\partial_{\beta_\ell}F$"
        else:
            raise ValueError("param_type must be 'gamma' or 'beta'")
        xlabel = f"Gate-level PSR {derivative_label}"
        ylabel = f"DST reconstruction {derivative_label}"

    if method == "maxabs" and normalize:
        lo, hi = -(1.0 + box_pad), +(1.0 + box_pad)
        ticks = [-1, -0.5, 0, 0.5, 1]
    else:
        m = float(max(np.max(np.abs(x)), np.max(np.abs(y)), 1e-12))
        m *= (1.0 + box_pad)
        lo, hi = -m, +m
        ticks = None

    fig, ax = plt.subplots(figsize=(6.8, 5.4), constrained_layout=True)
    ax.plot(x, y, "o", markersize=7.0)
    ax.plot([lo, hi], [lo, hi], "--", linewidth=2.5, color="C1")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.25)

    for sp in ax.spines.values():
        sp.set_linewidth(1.8)

    ax.tick_params(axis="both", which="major", direction="out", width=1.8, length=8, top=False, right=False)

    if ticks is not None:
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)

    ax.text(
        0.90,
        0.98,
        rf"$\max|\Delta|={max_dev:.2e}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=18,
    )

    if filename is not None:
        fig.savefig(filename, bbox_inches="tight")
        print(f"[Saved] {filename}")

    plt.show()


# ---------------------------------------------------------------------
# Exactness boundary cases
# ---------------------------------------------------------------------

def make_demo_rational_weights(G: nx.Graph) -> Dict[Edge, Fraction]:
    """
    Deterministic non-integer rational weights for exact auto-mode certification.
    """
    pattern = [Fraction(1, 2), Fraction(2, 3), Fraction(3, 2), Fraction(5, 3), Fraction(4, 3), Fraction(3, 4)]
    return {e: pattern[i % len(pattern)] for i, e in enumerate(edges_list(G))}



def exactness_boundary_case(
    G: nx.Graph,
    p: int = 3,
    ell: int = 1,
    *,
    label: str,
    param_type: str = "gamma",
    weights: Optional[Dict[Tuple[object, object], WeightLike]] = None,
    dst_mode: str = "auto",
    seed: int = 1234,
    tol: float = 1e-12,
    max_denominator: int = 4096,
    known_lattice_step: Optional[float] = None,
    trials: int = 40,
) -> Dict[str, object]:
    """
    Validate one frequency-lattice boundary case over several random angles.

    Exact DST-I certification is expected for integer, rational, and analytically
    supplied commensurate lattices. Without a common frequency lattice, exact
    certification must fail while exact=False still returns a relaxed rule.
    """
    if trials <= 0:
        raise ValueError("trials must be positive.")

    info = bandwidth_bound(
        G,
        p,
        ell,
        param_type=param_type,
        weights=weights,
        tol=tol,
        max_denominator=max_denominator,
    )
    relaxed_rule = dst_rule_from_bandinfo(
        info,
        dst_mode=dst_mode,
        exact=False,
        known_lattice_step=known_lattice_step,
    )

    certified_exact = False
    exact_failure = None
    try:
        dst_rule_from_bandinfo(
            info,
            dst_mode=dst_mode,
            exact=True,
            known_lattice_step=known_lattice_step,
        )
        certified_exact = True
    except ValueError as exc:
        exact_failure = str(exc)

    max_relaxed_error = 0.0
    max_exact_error = 0.0
    g_psr = 0.0
    g_relaxed = 0.0
    exact_value: Optional[float] = None
    relaxed_meta: Dict[str, object] = {}
    exact_meta: Optional[Dict[str, object]] = None

    for trial_idx in range(trials):
        gammas, betas = sample_random_qaoa_angles(
            p,
            seed=seed + 7919 * trial_idx,
            low=-0.8,
            high=0.8,
        )
        g_psr = grad_psr_layer(
            G,
            p,
            ell,
            gammas,
            betas,
            param_type=param_type,
            weights=weights,
        )
        g_relaxed, relaxed_meta = grad_dst_layer(
            G,
            p,
            ell,
            gammas,
            betas,
            weights=weights,
            dst_mode=dst_mode,
            exact=False,
            param_type=param_type,
            tol=tol,
            max_denominator=max_denominator,
            known_lattice_step=known_lattice_step,
        )
        max_relaxed_error = max(max_relaxed_error, float(abs(g_psr - g_relaxed)))

        if certified_exact:
            exact_value, exact_meta = grad_dst_layer(
                G,
                p,
                ell,
                gammas,
                betas,
                weights=weights,
                dst_mode=dst_mode,
                exact=True,
                param_type=param_type,
                tol=tol,
                max_denominator=max_denominator,
                known_lattice_step=known_lattice_step,
            )
            max_exact_error = max(max_exact_error, float(abs(g_psr - exact_value)))

    exact_error = max_exact_error if certified_exact else None

    print(
        f"\n=== [Boundary {label}] param_type={param_type}, p={p}, ell={ell}, "
        f"dst_mode={dst_mode}, trials={trials}"
    )
    print(f"    relaxed exact_rule flag = {bool(relaxed_rule['exact_rule'])}")
    print(f"    K_modes={int(relaxed_rule['K_modes'])}, lattice_step={float(relaxed_rule['lattice_step']):.12g}")
    if certified_exact:
        print(f"    exact=True certified: yes, max |PSR-DST_exact| = {exact_error:.3e}")
    else:
        print(f"    exact=True certified: no, reason: {exact_failure}")
    print(f"    max relaxed |PSR-DST_relaxed| = {max_relaxed_error:.3e}")

    return {
        "label": label,
        "param_type": param_type,
        "trials": int(trials),
        "g_psr": float(g_psr),
        "g_dst_relaxed": float(g_relaxed),
        "g_dst_exact": float(exact_value) if exact_value is not None else None,
        "relaxed_error": float(max_relaxed_error),
        "exact_error": exact_error,
        "certified_exact": bool(certified_exact),
        "exact_failure": exact_failure,
        "known_lattice_step": known_lattice_step,
        "info": info,
        "relaxed_rule": relaxed_rule,
        "relaxed_meta": relaxed_meta,
        "exact_meta": exact_meta,
    }


def exactness_boundary_suite(
    p: int = 3,
    ell: int = 1,
    *,
    param_type: str = "gamma",
    dst_mode: str = "auto",
    seed: int = 1234,
    tol: float = 1e-12,
    max_denominator: int = 4096,
    n_path: int = 8,
    trials: int = 40,
) -> Dict[str, object]:
    """
    Run four canonical frequency-lattice boundary cases on one path graph:
    - integer weights: exact auto mode succeeds;
    - noninteger rational weights: exact auto mode succeeds;
    - commensurate irrational weights: a supplied common lattice is exact;
    - incommensurate weights: exact auto mode refuses certification.
    """
    G = build_path_graph(n_path)
    cases = {
        "integer": {
            "weights": make_integer_weights(G, low=1, high=3, seed=seed + 11),
            "known_lattice_step": None,
        },
        "rational": {
            "weights": make_demo_rational_weights(G),
            "known_lattice_step": None,
        },
        "commensurate_irrational": {
            "weights": make_commensurate_irrational_weights(G),
            "known_lattice_step": 2.0 * float(np.sqrt(2.0)) if param_type == "gamma" else None,
        },
        "incommensurate": {
            "weights": make_incommensurate_weights(G),
            "known_lattice_step": None,
        },
    }

    results = {}
    for idx, (label, case) in enumerate(cases.items()):
        results[label] = exactness_boundary_case(
            G,
            p=p,
            ell=ell,
            label=label,
            param_type=param_type,
            weights=case["weights"],
            dst_mode=dst_mode,
            seed=seed + 101 * idx,
            tol=tol,
            max_denominator=max_denominator,
            known_lattice_step=case["known_lattice_step"],
            trials=trials,
        )

    if param_type == "gamma":
        contact_edges = results["incommensurate"]["info"]["ball_edges"]
        contact_weights = weights_on_graph(G, cases["incommensurate"]["weights"], preserve_type=False)
        contact_values = np.asarray([float(contact_weights[e]) for e in contact_edges], dtype=float)
        if not (
            np.any(np.isclose(contact_values, 1.0, rtol=0.0, atol=1e-12))
            and np.any(np.isclose(contact_values, np.sqrt(2.0), rtol=0.0, atol=1e-12))
        ):
            raise RuntimeError("The selected contact region does not contain both 1 and sqrt(2).")

    expected_exact = {
        "integer": True,
        "rational": True,
        "commensurate_irrational": True,
        "incommensurate": param_type == "beta",
    }
    for label, should_certify in expected_exact.items():
        if bool(results[label]["certified_exact"]) != should_certify:
            raise AssertionError(
                f"Unexpected exact-certification result for {param_type} case '{label}'."
            )

    return {
        "graph": G,
        "results": results,
    }

# ---------------------------------------------------------------------
# Ready-to-run demonstration
# ---------------------------------------------------------------------

def demo_all(seed: int = 1234, dst_mode: str = "auto") -> None:
    rng = np.random.default_rng(seed)

    # Path with integer weights
    G1 = build_path_graph(16)
    W1 = make_integer_weights(G1, low=1, high=3, seed=101)
    plot_graph_with_weights(G1, W1, title="Path graph (integer weights)")

    experiment_equivalence_all_layers(G1, p=3, trials=4, weights=W1, dst_mode=dst_mode, param_type="gamma", seed=seed)
    experiment_equivalence_all_layers(G1, p=3, trials=4, weights=W1, dst_mode=dst_mode, param_type="beta", seed=seed)
    experiment_equivalence_full_gradient(G1, p=3, trials=4, weights=W1, dst_mode=dst_mode, seed=seed)

    spectrum_check_slice(G1, p=3, ell=1, param_type="gamma", weights=W1, dst_mode=dst_mode, seed=seed)
    spectrum_check_slice(G1, p=3, ell=1, param_type="beta", weights=W1, dst_mode=dst_mode, seed=seed)

    variance_experiment(G1, p=3, ell=1, param_type="gamma", weights=W1, dst_mode=dst_mode, total_shots=20000, repeats=80, sigma=1.0, seed=seed)
    variance_experiment(G1, p=3, ell=1, param_type="beta", weights=W1, dst_mode=dst_mode, total_shots=20000, repeats=80, sigma=1.0, seed=seed)

    curve_gamma = variance_scaling_curve(
        G1,
        p=3,
        ell=1,
        param_type="gamma",
        weights=W1,
        dst_mode=dst_mode,
        shot_budgets=(4000, 8000, 16000, 32000),
        repeats=80,
        sigma=1.0,
        seed=seed,
        fixed_instance=True,
    )
    plot_variance_scaling_curve(curve_gamma)

    exactness_boundary_suite(p=3, ell=1, param_type="gamma", dst_mode=dst_mode, seed=seed)

    # Grid with integer weights
    G2 = build_grid_graph(4, 4)
    W2 = make_integer_weights(G2, low=1, high=3, seed=202)
    plot_graph_with_weights(G2, W2, title="4x4 grid (integer weights)")

    experiment_equivalence_all_layers(G2, p=3, trials=3, weights=W2, dst_mode=dst_mode, param_type="gamma", seed=seed)
    experiment_equivalence_all_layers(G2, p=3, trials=3, weights=W2, dst_mode=dst_mode, param_type="beta", seed=seed)
    experiment_equivalence_full_gradient(G2, p=3, trials=3, weights=W2, dst_mode=dst_mode, seed=seed)

    spectrum_check_slice(G2, p=3, ell=1, param_type="gamma", weights=W2, dst_mode=dst_mode, seed=seed)
    spectrum_check_slice(G2, p=3, ell=1, param_type="beta", weights=W2, dst_mode=dst_mode, seed=seed)

    variance_experiment(G2, p=3, ell=1, param_type="gamma", weights=W2, dst_mode=dst_mode, total_shots=30000, repeats=60, sigma=1.0, seed=seed)
    variance_experiment(G2, p=3, ell=1, param_type="beta", weights=W2, dst_mode=dst_mode, total_shots=30000, repeats=60, sigma=1.0, seed=seed)

    # Scaling by geometry bounds only
    run_scaling_analysis(p=6, dst_mode=dst_mode, metric="all_gamma", seed=seed, show=True)
    run_scaling_analysis(p=6, dst_mode=dst_mode, metric="all_beta", seed=seed, show=True)
    run_scaling_analysis(p=6, dst_mode=dst_mode, metric="full_gradient", seed=seed, show=True)

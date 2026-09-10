"""Unified plotting module for all experiments.

All figures are rendered to files via the Agg non-interactive backend.
Each public function accepts an optional ``save_path`` argument; when
supplied the figure is saved and then closed.  When ``save_path`` is None
the figure remains open (useful in interactive sessions).

Functions
---------
* :func:`plot_jump_scenarios`      – three jump-path geometries in (X, I) space.
* :func:`plot_de_finetti_value`    – analytical vs MC De Finetti value function.
* :func:`plot_sample_paths`        – surplus paths with barrier(s).
* :func:`plot_free_boundary`       – b(i) with critical point i*.
* :func:`plot_state_partition`     – regions C, D1, D2 in (i, x) space.
* :func:`plot_small_q_convergence` – convergence metrics for small-q study.
"""

from __future__ import annotations

import os
from typing import Callable

import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _save_or_show(fig: plt.Figure, save_path: str | None) -> None:
    """Save figure to *save_path* (creating parent dirs as needed), then close."""
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Jump scenarios
# ---------------------------------------------------------------------------

def plot_jump_scenarios(save_path: str | None = None) -> None:
    """Plot the three jump scenarios (a), (b), (c) in the (X, I) state space.

    Each sub-panel shows:

    * The diagonal x = i as a dashed boundary.
    * The path traced by (X, I) during the instantaneous dividend jump.
    * Pre-jump and post-jump states as markers.

    Scenario labels:

    * (a) Horizontal: x_pre=3, i_pre=1, ΔD=1 – path stays above i_pre.
    * (b) Diagonal:   x_pre=2, i_pre=2, ΔD=1.5 – path follows the diagonal.
    * (c) Hockey-stick: x_pre=3, i_pre=1, ΔD=3 – horizontal then diagonal.

    Parameters
    ----------
    save_path : str, optional
        File path for saving the figure.  If None, the figure is left open.
    """
    scenarios = [
        dict(label="(a) Horizontal", x_pre=3.0, i_pre=1.0, delta_d=1.0, color="steelblue"),
        dict(label="(b) Diagonal",   x_pre=2.0, i_pre=2.0, delta_d=1.5, color="darkorange"),
        dict(label="(c) Hockey-stick", x_pre=3.0, i_pre=1.0, delta_d=3.0, color="forestgreen"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    fig.suptitle("Jump Scenarios in $(X, I)$ State Space", fontsize=13)

    for ax, sc in zip(axes, scenarios):
        x_pre, i_pre, delta_d = sc["x_pre"], sc["i_pre"], sc["delta_d"]
        gap = x_pre - i_pre
        color = sc["color"]

        # Build path
        horiz_len = min(gap, delta_d)
        diag_len = max(0.0, delta_d - gap)

        path_x = [x_pre]
        path_i = [i_pre]

        # Horizontal segment
        if horiz_len > 0:
            path_x.append(x_pre - horiz_len)
            path_i.append(i_pre)

        # Diagonal segment
        if diag_len > 0:
            start_diag = i_pre  # (i_pre, i_pre) after horizontal
            path_x.append(start_diag - diag_len)
            path_i.append(start_diag - diag_len)

        path_x = np.array(path_x)
        path_i = np.array(path_i)

        x_lim = max(x_pre + 0.5, 3.5)
        i_lim_min = max(0.0, min(path_i) - 0.5)

        # Diagonal boundary
        diag_vals = np.linspace(i_lim_min, x_lim, 100)
        ax.plot(diag_vals, diag_vals, "k--", lw=1.2, label="$x = i$ (diagonal)")

        # Jump path
        ax.plot(path_i, path_x, color=color, lw=2.5, zorder=3, label="path")
        ax.scatter([path_i[0]], [path_x[0]], color=color, s=80, zorder=5,
                   marker="o", label="pre-jump")
        ax.scatter([path_i[-1]], [path_x[-1]], color=color, s=80, zorder=5,
                   marker="s", label="post-jump")

        ax.set_xlabel("$i$ (running infimum)", fontsize=10)
        ax.set_ylabel("$x$ (surplus)", fontsize=10)
        ax.set_title(sc["label"], fontsize=11)
        ax.set_xlim(-0.1, x_lim)
        ax.set_ylim(i_lim_min - 0.1, x_lim)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 2. De Finetti value function
# ---------------------------------------------------------------------------

def plot_de_finetti_value(
    x_grid: np.ndarray,
    analytical_values: np.ndarray,
    mc_values: np.ndarray | None = None,
    mc_errors: np.ndarray | None = None,
    b_circ: float | None = None,
    params: dict | None = None,
    save_path: str | None = None,
) -> None:
    """Plot the analytical De Finetti value function V₀(x) vs MC estimates.

    Parameters
    ----------
    x_grid : np.ndarray
        Array of surplus levels x.
    analytical_values : np.ndarray
        V₀(x) values computed analytically.
    mc_values : np.ndarray, optional
        Monte Carlo estimates at each x.
    mc_errors : np.ndarray, optional
        Standard errors for MC estimates (used for 95 % CI shading).
    b_circ : float, optional
        Optimal barrier b∘ (plotted as a vertical dashed line).
    params : dict, optional
        Parameter dictionary for display in the legend
        (keys ``'mu'``, ``'sigma'``, ``'rho'``).
    save_path : str, optional
        Output file path.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    label = "Analytical $V_0(x)$"
    if params:
        label += f"  (μ={params.get('mu')}, σ={params.get('sigma')}, ρ={params.get('rho')})"
    ax.plot(x_grid, analytical_values, "b-", lw=2, label=label)

    if mc_values is not None:
        ax.plot(x_grid, mc_values, "r--", lw=1.5, label="MC estimate")
        if mc_errors is not None:
            ci = 1.96 * mc_errors
            ax.fill_between(x_grid, mc_values - ci, mc_values + ci,
                            color="red", alpha=0.15, label="95% CI")

    if b_circ is not None:
        ax.axvline(b_circ, color="gray", ls=":", lw=1.5, label=f"$b^\\circ = {b_circ:.3f}$")

    ax.set_xlabel("Surplus $x$", fontsize=11)
    ax.set_ylabel("$V_0(x)$", fontsize=11)
    ax.set_title("De Finetti Value Function ($q = 0$)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 3. Sample paths
# ---------------------------------------------------------------------------

def plot_sample_paths(
    paths: list[dict],
    b_circ: float | None = None,
    b_func: Callable[[float], float] | None = None,
    save_path: str | None = None,
) -> None:
    """Plot sample surplus paths (X_t) with optional barrier(s).

    Parameters
    ----------
    paths : list[dict]
        Each dict must contain ``'t'`` (time array) and ``'X'`` (surplus array).
        Optionally also ``'I'`` (running infimum array).
    b_circ : float, optional
        Fixed barrier level (plotted as a horizontal dashed line).
    b_func : callable, optional
        Moving barrier b(i) → plotted along I(t) of each path.
    save_path : str, optional
        Output file path.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(paths)))

    for k, (path, color) in enumerate(zip(paths, colors)):
        t = path["t"]
        X = path["X"]
        ax.plot(t, X, color=color, lw=1.2, alpha=0.85,
                label=f"Path {k + 1}" if k < 5 else None)
        if "I" in path:
            ax.plot(t, path["I"], color=color, lw=0.7, ls=":", alpha=0.6)

    if b_circ is not None:
        ax.axhline(b_circ, color="black", ls="--", lw=1.8,
                   label=f"Barrier $b^\\circ = {b_circ:.3f}$")

    if b_func is not None and paths:
        t = paths[0]["t"]
        if "I" in paths[0]:
            I = paths[0]["I"]
            b_t = np.array([float(b_func(float(ii))) for ii in I])
            ax.plot(t, b_t, "k-.", lw=1.8, label="Moving barrier $b(I_t)$")

    ax.set_xlabel("Time $t$", fontsize=11)
    ax.set_ylabel("Surplus $X_t$", fontsize=11)
    ax.set_title("Sample Surplus Paths", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 4. Free boundary b(i)
# ---------------------------------------------------------------------------

def plot_free_boundary(
    i_grid: np.ndarray,
    b_values: np.ndarray,
    i_star: float | None = None,
    b_circ: float | None = None,
    save_path: str | None = None,
) -> None:
    """Plot the free boundary b(i) with the critical point i* marked.

    Parameters
    ----------
    i_grid : np.ndarray
        Grid of i values.
    b_values : np.ndarray
        Free boundary b(i) on i_grid.
    i_star : float, optional
        Critical point i*; plotted as a vertical/diagonal marker.
    b_circ : float, optional
        Classical barrier b∘; plotted as a horizontal reference line.
    save_path : str, optional
        Output file path.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(i_grid, b_values, "b-", lw=2.5, label="$b(i; q)$")
    ax.plot(i_grid, i_grid, "k--", lw=1.2, label="Diagonal $b = i$")

    if b_circ is not None:
        ax.axhline(b_circ, color="gray", ls=":", lw=1.5,
                   label=f"$b^\\circ = {b_circ:.3f}$")

    if i_star is not None:
        ax.axvline(i_star, color="red", ls="--", lw=1.5,
                   label=f"$i^* = {i_star:.3f}$")
        ax.scatter([i_star], [i_star], color="red", s=80, zorder=5)

    ax.set_xlabel("Running infimum $i$", fontsize=11)
    ax.set_ylabel("Barrier $b(i)$", fontsize=11)
    ax.set_title("Free Boundary $b(i)$", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 5. State partition
# ---------------------------------------------------------------------------

def plot_state_partition(
    i_grid: np.ndarray,
    b_values: np.ndarray,
    i_star: float | None = None,
    save_path: str | None = None,
) -> None:
    """2D plot of the state-space partition into regions C, D1, D2.

    The (i, x) plane is colour-coded by region:

    * **C**  (continuation):  i ≤ x ≤ b(i), i < i*.
    * **D1** (dividend, above barrier): x > b(i), i < i*.
    * **D2** (dividend, i ≥ i*): i ≥ i*.

    Parameters
    ----------
    i_grid : np.ndarray
        Grid of i values (from ODE solution).
    b_values : np.ndarray
        Barrier values on i_grid.
    i_star : float, optional
        Critical point i*.
    save_path : str, optional
        Output file path.
    """
    from scipy.interpolate import interp1d

    fig, ax = plt.subplots(figsize=(7, 6))

    b_max = float(np.max(b_values)) * 1.3
    x_plot = np.linspace(0, b_max, 400)
    i_plot = np.linspace(0, b_max, 400)
    XX, II = np.meshgrid(x_plot, i_plot)

    b_interp = interp1d(i_grid, b_values, kind="linear",
                         bounds_error=False,
                         fill_value=(b_values[0], b_values[-1]))
    i_star_val = i_star if i_star is not None else float(i_grid[-1])

    region_map = np.full(XX.shape, np.nan)
    for r in range(XX.shape[0]):
        for c in range(XX.shape[1]):
            xi, ii = XX[r, c], II[r, c]
            if xi < ii:
                continue  # outside domain
            if ii >= i_star_val:
                region_map[r, c] = 2.0  # D2
            elif xi > b_interp(ii) + 1e-10:
                region_map[r, c] = 1.0  # D1
            else:
                region_map[r, c] = 0.0  # C

    cmap = matplotlib.colors.ListedColormap(
        ["#d0eaff", "#ffe0a0", "#d0f0d0"]
    )
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

    im = ax.pcolormesh(i_plot, x_plot, region_map,
                        cmap=cmap, norm=norm, shading="auto", alpha=0.7)

    # Overlay boundary curves
    ax.plot(i_grid, b_values, "b-", lw=2.5, label="$b(i)$")
    ax.plot(i_plot, i_plot, "k--", lw=1.2, label="Diagonal $x = i$")
    if i_star is not None:
        ax.axvline(i_star, color="red", ls="--", lw=1.5,
                   label=f"$i^* = {i_star:.3f}$")

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#d0eaff", label="$\\mathcal{C}$ (continuation)"),
        Patch(facecolor="#ffe0a0", label="$D_1$ (above barrier)"),
        Patch(facecolor="#d0f0d0", label="$D_2$ ($i \\geq i^*$)"),
    ]
    ax.legend(handles=legend_elements + [
        plt.Line2D([0], [0], color="b", lw=2, label="$b(i)$"),
        plt.Line2D([0], [0], color="k", ls="--", lw=1, label="$x=i$"),
    ], fontsize=9, loc="upper left")

    ax.set_xlabel("Running infimum $i$", fontsize=11)
    ax.set_ylabel("Surplus $x$", fontsize=11)
    ax.set_title("State-Space Partition", fontsize=12)
    ax.set_xlim(0, b_max)
    ax.set_ylim(0, b_max)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 6. Small-q convergence
# ---------------------------------------------------------------------------

def plot_small_q_convergence(
    q_values: list[float],
    sup_errors: np.ndarray,
    i_grid: np.ndarray,
    boundary_data_dict: dict,
    b_circ: float,
    save_path: str | None = None,
) -> None:
    """Plot convergence metrics for the small-q experiment.

    Creates a 2×2 grid of panels:

    * Top-left:  Free boundaries b(i; q) vs i for each q.
    * Top-right: sup_i |b(i;q) − b∘| vs q on a log-log scale.
    * Bottom-left: max_i |b'(i;q)| vs q.
    * Bottom-right: i*(q) vs q.

    Parameters
    ----------
    q_values : list[float]
        Sequence of q values (decreasing).
    sup_errors : np.ndarray
        sup_i |b(i;q) − b∘| for each q.
    i_grid : np.ndarray
        Common i grid for boundary plots (used for the reference diagonal).
    boundary_data_dict : dict
        Dictionary mapping q → per-q metric dict (with ``'i_grid'``,
        ``'b_values'``, ``'max_slope'``, ``'i_star'``).
    b_circ : float
        Classical (q = 0) barrier level.
    save_path : str, optional
        Output file path.
    """
    q_arr = np.array(q_values)

    fig = plt.figure(figsize=(12, 9))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(q_values)))

    # Top-left: boundaries
    for q, color, data in zip(q_values, colors, boundary_data_dict.values()):
        ax1.plot(data["i_grid"], data["b_values"], color=color, lw=1.5,
                 label=f"$q={q}$")
    ax1.axhline(b_circ, color="black", ls="--", lw=1.5, label=f"$b^\\circ={b_circ:.3f}$")
    ax1.plot(i_grid, i_grid, "k:", lw=0.9)
    ax1.set_xlabel("$i$"); ax1.set_ylabel("$b(i; q)$")
    ax1.set_title("Free boundaries $b(i; q)$")
    ax1.legend(fontsize=7, ncol=2); ax1.grid(True, alpha=0.3)

    # Top-right: sup errors (log-log)
    ax2.loglog(q_arr, sup_errors + 1e-16, "bo-", lw=1.8, ms=6)
    ax2.set_xlabel("$q$"); ax2.set_ylabel("$\\sup_i |b(i;q) - b^\\circ|$")
    ax2.set_title("Boundary sup-error vs $q$")
    ax2.grid(True, which="both", alpha=0.3)

    # Bottom-left: max slope
    max_slopes = np.array([d["max_slope"] for d in boundary_data_dict.values()])
    ax3.semilogy(q_arr, max_slopes + 1e-16, "rs-", lw=1.8, ms=6)
    ax3.set_xlabel("$q$"); ax3.set_ylabel("$\\max_i |b'(i;q)|$")
    ax3.set_title("Max slope of boundary")
    ax3.grid(True, which="both", alpha=0.3)

    # Bottom-right: i*
    i_stars = np.array([d["i_star"] for d in boundary_data_dict.values()])
    ax4.semilogy(q_arr, i_stars, "g^-", lw=1.8, ms=6)
    ax4.set_xlabel("$q$"); ax4.set_ylabel("$i^*(q)$")
    ax4.set_title("Critical point $i^*(q)$")
    ax4.grid(True, which="both", alpha=0.3)

    fig.suptitle("Small-$q$ Convergence to De Finetti Benchmark", fontsize=13)
    _save_or_show(fig, save_path)

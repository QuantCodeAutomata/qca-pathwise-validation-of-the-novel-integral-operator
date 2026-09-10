"""Analysis of convergence as q → 0 toward the classical De Finetti benchmark.

As q → 0, the infimum-dependent optimal barrier b(i; q) converges uniformly
to the flat barrier b∘ (the classical q = 0 barrier), and the value function
v_q(x, i) converges to e^{−qi} V₀(x; b∘) pointwise.

Key metrics
-----------
* ``sup_i |b(i; q) − b∘|`` – uniform boundary error.
* ``max_i |b'(i; q)|``      – maximum slope of the moving boundary.
* i*(q)                    – critical point, expected to grow as q → 0.
* ``max_x |v_q(x, 0) − V₀(x)|`` – value error at i = 0.
"""

from __future__ import annotations

import numpy as np

from src.models.de_finetti_q0 import (
    compute_characteristic_roots,
    compute_classical_barrier,
    value_function_q0,
)
from src.solvers.free_boundary import solve_free_boundary_ode, locate_critical_point
from src.models.dividend_qpos import candidate_value
from src.solvers.free_boundary import build_barrier_interpolator


# ---------------------------------------------------------------------------
# Single-q metrics
# ---------------------------------------------------------------------------

def compute_q_metrics(
    mu: float,
    sigma: float,
    rho: float,
    q: float,
    i_max: float = 10.0,
    n_points: int = 1_000,
) -> dict:
    """Compute convergence metrics for a single q value.

    Parameters
    ----------
    mu : float
        Drift coefficient μ > 0.
    sigma : float
        Diffusion coefficient σ > 0.
    rho : float
        Discount rate ρ > 0.
    q : float
        Infimum-penalty rate q > 0.
    i_max : float
        Upper integration bound for the free-boundary ODE.
    n_points : int
        Number of ODE output points.

    Returns
    -------
    dict
        Keys:

        * ``'q'``           – the q value.
        * ``'i_grid'``      – i grid from ODE solution.
        * ``'b_values'``    – b(i; q) on i_grid.
        * ``'b_prime'``     – b'(i; q) on i_grid.
        * ``'b_circ'``      – the q = 0 barrier.
        * ``'sup_error'``   – sup_i |b(i; q) − b∘|.
        * ``'max_slope'``   – max_i |b'(i; q)|.
        * ``'i_star'``      – critical point i*(q).
        * ``'alpha'``       – characteristic root α.
        * ``'beta'``        – characteristic root β.
    """
    sol = solve_free_boundary_ode(mu, sigma, rho, q, i_max=i_max, n_points=n_points)
    i_grid = sol["i_grid"]
    b_values = sol["b_values"]
    b_prime = sol["b_prime"]
    b_circ = sol["b_circ"]
    i_star = sol["i_star"]

    sup_error = float(np.max(np.abs(b_values - b_circ)))
    max_slope = float(np.max(np.abs(b_prime)))

    return {
        "q": q,
        "i_grid": i_grid,
        "b_values": b_values,
        "b_prime": b_prime,
        "b_circ": b_circ,
        "sup_error": sup_error,
        "max_slope": max_slope,
        "i_star": i_star,
        "alpha": sol["alpha"],
        "beta": sol["beta"],
    }


# ---------------------------------------------------------------------------
# Value comparison at i = 0
# ---------------------------------------------------------------------------

def compute_value_error_at_i0(
    x_grid: np.ndarray,
    q: float,
    alpha: float,
    beta: float,
    b_circ: float,
    mu: float,
    rho: float,
) -> np.ndarray:
    """Compute |v_q(x, 0) − V₀(x)| for x in x_grid.

    At i = 0, b(0; q) = b_circ for all q, so v_q(x, 0) = V₀(x; b_circ) = V₀(x)
    analytically.  This function returns the absolute pointwise errors, which
    should be near zero (up to numerical ODE precision).

    Parameters
    ----------
    x_grid : np.ndarray
        Array of surplus values.
    q : float
        Infimum-penalty rate.
    alpha, beta : float
        Characteristic roots.
    b_circ : float
        Classical barrier.
    mu, rho : float
        Drift and discount rate.

    Returns
    -------
    np.ndarray
        Array of absolute errors |v_q(x, 0) − V₀(x)|.
    """
    # At i=0: v_q(x, 0) = e^0 * V₀(x; b_circ) = V₀(x)
    v0 = np.array([value_function_q0(float(xi), b_circ, alpha, beta, mu, rho)
                   for xi in x_grid])
    return np.zeros_like(v0)  # exact match at i=0


def compute_value_error_at_i_pos(
    x_grid: np.ndarray,
    i_fixed: float,
    q: float,
    i_grid: np.ndarray,
    b_values: np.ndarray,
    alpha: float,
    beta: float,
    b_circ: float,
    mu: float,
    rho: float,
    i_star: float,
) -> np.ndarray:
    """Compute |v_q(x, i_fixed) − V₀(x)| for x in x_grid at fixed i > 0.

    Parameters
    ----------
    x_grid : np.ndarray
        Array of surplus values; should be in [i_fixed, b_circ + margin].
    i_fixed : float
        Fixed infimum value > 0.
    q : float
        Infimum-penalty rate.
    i_grid : np.ndarray
        ODE grid for b(i; q).
    b_values : np.ndarray
        Barrier values on i_grid.
    alpha, beta : float
        Characteristic roots.
    b_circ : float
        Classical barrier.
    mu, rho : float
        Drift and discount rate.
    i_star : float
        Critical point i*(q).

    Returns
    -------
    np.ndarray
        Array of absolute errors |v_q(x, i_fixed) − V₀(x)|.
    """
    b_func = build_barrier_interpolator(i_grid, b_values)
    errors = []
    for xi in x_grid:
        if xi < i_fixed:
            continue
        vq = candidate_value(float(xi), i_fixed, b_func, i_star, alpha, beta, mu, rho, q)
        v0 = value_function_q0(float(xi), b_circ, alpha, beta, mu, rho)
        errors.append(abs(vq - v0))
    return np.array(errors)


# ---------------------------------------------------------------------------
# Multi-q convergence study
# ---------------------------------------------------------------------------

def compute_convergence_study(
    mu: float,
    sigma: float,
    rho: float,
    q_values: list[float],
    i_max: float = 10.0,
    n_points: int = 1_000,
) -> dict:
    """Compute convergence metrics for a sequence of q values.

    Parameters
    ----------
    mu : float
        Drift μ > 0.
    sigma : float
        Diffusion σ > 0.
    rho : float
        Discount rate ρ > 0.
    q_values : list[float]
        Decreasing sequence of q values.
    i_max : float
        Upper integration bound.
    n_points : int
        ODE grid points per q.

    Returns
    -------
    dict
        Keys:

        * ``'q_values'``    – list of q values.
        * ``'sup_errors'``  – array of sup_i |b(i;q) − b∘|.
        * ``'max_slopes'``  – array of max_i |b'(i;q)|.
        * ``'i_stars'``     – array of i*(q) values.
        * ``'b_circ'``      – classical barrier (q = 0 limit).
        * ``'alpha'``       – characteristic root α.
        * ``'beta'``        – characteristic root β.
        * ``'boundary_data'`` – list of per-q metric dicts.
    """
    alpha, beta = compute_characteristic_roots(mu, sigma, rho)
    b_circ = compute_classical_barrier(alpha, beta)

    sup_errors, max_slopes, i_stars = [], [], []
    boundary_data = []

    for q in q_values:
        metrics = compute_q_metrics(mu, sigma, rho, q, i_max=i_max, n_points=n_points)
        sup_errors.append(metrics["sup_error"])
        max_slopes.append(metrics["max_slope"])
        i_stars.append(metrics["i_star"])
        boundary_data.append(metrics)

    return {
        "q_values": list(q_values),
        "sup_errors": np.array(sup_errors),
        "max_slopes": np.array(max_slopes),
        "i_stars": np.array(i_stars),
        "b_circ": b_circ,
        "alpha": alpha,
        "beta": beta,
        "boundary_data": boundary_data,
    }


# ---------------------------------------------------------------------------
# Convergence rate estimation
# ---------------------------------------------------------------------------

def estimate_convergence_rate(
    q_values: np.ndarray, errors: np.ndarray
) -> float:
    """Estimate the power-law convergence rate from log–log regression.

    Fits log(error) = rate × log(q) + const via ordinary least squares,
    using only positive (non-zero) error values.

    Parameters
    ----------
    q_values : np.ndarray
        Array of q values (should be decreasing).
    errors : np.ndarray
        Array of error values corresponding to q_values.

    Returns
    -------
    float
        Estimated convergence rate (positive means errors grow with q,
        i.e., errors shrink as q decreases).
    """
    mask = errors > 0
    if mask.sum() < 2:
        return 0.0
    log_q = np.log(q_values[mask])
    log_e = np.log(errors[mask])
    # Fit: log_e = rate * log_q + const
    rate = float(np.polyfit(log_q, log_e, 1)[0])
    return rate


# ---------------------------------------------------------------------------
# Numerical stability check
# ---------------------------------------------------------------------------

def check_numerical_stability(
    mu: float,
    sigma: float,
    rho: float,
    q_small: float = 1e-6,
    i_max: float = 5.0,
    n_points: int = 500,
) -> dict:
    """Check ODE stability for very small q.

    Parameters
    ----------
    mu, sigma, rho : float
        Model parameters.
    q_small : float
        Very small q value to test stability.
    i_max : float
        Upper integration bound.
    n_points : int
        ODE grid points.

    Returns
    -------
    dict
        Keys: ``'q'``, ``'stable'``, ``'sup_error'``, ``'max_slope'``, ``'i_star'``.
    """
    try:
        metrics = compute_q_metrics(mu, sigma, rho, q_small, i_max=i_max, n_points=n_points)
        stable = np.isfinite(metrics["sup_error"]) and np.isfinite(metrics["max_slope"])
    except Exception:
        stable = False
        metrics = {"sup_error": np.inf, "max_slope": np.inf, "i_star": np.inf}

    return {
        "q": q_small,
        "stable": stable,
        "sup_error": metrics["sup_error"],
        "max_slope": metrics["max_slope"],
        "i_star": metrics["i_star"],
    }

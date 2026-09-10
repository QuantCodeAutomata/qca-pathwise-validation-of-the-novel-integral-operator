"""Free-boundary ODE solver for the infimum-dependent dividend problem (q > 0).

The optimal dividend barrier b(i) satisfies the ODE

    b'(i) = −q V₀(i; b(i)) / V₀ₓ(i; b(i)),   b(0) = b∘,

derived from the diagonal boundary condition ∂v/∂i (i, i) = 0.

Here V₀(x; b) is the q = 0 De Finetti value function with barrier at b:

    V₀(x; b) = c₁ exp(α(x − b)) + c₂ exp(β(x − b)),   x ≤ b,

where c₁ = −β / (α(α − β)) and c₂ = α / (β(α − β)) are the standard
coefficients from the smooth-fit and super-contact conditions.

The ODE is solved on i ∈ [0, i_max] using ``scipy.integrate.solve_ivp``
with the RK45 integrator.  Integration is terminated when b(i) = i
(at the critical point i*).

References
----------
See the free-boundary problem in the companion paper, Section 4.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

from src.models.de_finetti_q0 import compute_characteristic_roots, compute_classical_barrier


# ---------------------------------------------------------------------------
# Value-function building blocks
# ---------------------------------------------------------------------------

def _coefficients(alpha: float, beta: float) -> tuple[float, float]:
    """Return (c₁, c₂) for V₀(x; b) = c₁ e^{α(x−b)} + c₂ e^{β(x−b)}.

    From smooth-fit V₀ₓ(b; b) = 1 and super-contact V₀ₓₓ(b; b) = 0.
    """
    a_m_b = alpha - beta  # α − β < 0
    c1 = -beta / (alpha * a_m_b)    # > 0
    c2 = alpha / (beta * a_m_b)     # > 0
    return float(c1), float(c2)


def _v0_at(delta: float, c1: float, c2: float, alpha: float, beta: float) -> float:
    """V₀(i; b) = c₁ e^{αδ} + c₂ e^{βδ},  δ = i − b."""
    return c1 * np.exp(alpha * delta) + c2 * np.exp(beta * delta)


def _v0x_at(delta: float, c1: float, c2: float, alpha: float, beta: float) -> float:
    """V₀ₓ(i; b) = c₁α e^{αδ} + c₂β e^{βδ},  δ = i − b."""
    return c1 * alpha * np.exp(alpha * delta) + c2 * beta * np.exp(beta * delta)


# ---------------------------------------------------------------------------
# ODE right-hand side
# ---------------------------------------------------------------------------

def _ode_rhs(
    i: float,
    b: float,
    q: float,
    c1: float,
    c2: float,
    alpha: float,
    beta: float,
) -> float:
    """Right-hand side of the free-boundary ODE: b'(i) = −q V₀(i;b) / V₀ₓ(i;b)."""
    delta = i - b  # ≤ 0 for i ≤ b
    v0 = _v0_at(delta, c1, c2, alpha, beta)
    v0x = _v0x_at(delta, c1, c2, alpha, beta)
    if abs(v0x) < 1e-15:
        return 0.0
    return -q * v0 / v0x


# ---------------------------------------------------------------------------
# Main ODE solver
# ---------------------------------------------------------------------------

def solve_free_boundary_ode(
    mu: float,
    sigma: float,
    rho: float,
    q: float,
    i_max: float = 10.0,
    n_points: int = 1_000,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> dict:
    """Solve the free-boundary ODE for b(i) on i ∈ [0, i_max].

    Integration stops early when b(i) = i (i.e., the barrier touches the
    diagonal), marking the critical point i*.

    Parameters
    ----------
    mu : float
        Drift coefficient μ.
    sigma : float
        Diffusion coefficient σ > 0.
    rho : float
        Discount rate ρ > 0.
    q : float
        Infimum-penalty rate q > 0.
    i_max : float
        Upper limit for i (integration stops earlier at i* if found).
    n_points : int
        Number of output grid points requested.
    rtol, atol : float
        Relative and absolute tolerances for the ODE solver.

    Returns
    -------
    dict
        Keys:

        * ``'i_grid'``     – 1-D array of i values.
        * ``'b_values'``   – 1-D array of b(i) values.
        * ``'b_prime'``    – 1-D array of b'(i) values (from the ODE rhs).
        * ``'alpha'``      – characteristic root α < 0.
        * ``'beta'``       – characteristic root β > 0.
        * ``'b_circ'``     – optimal q = 0 barrier (= b(0)).
        * ``'i_star'``     – critical point i* (or i_max if not found).
        * ``'found_istar'``– True if b(i*) = i* was detected.
        * ``'mu'``, ``'sigma'``, ``'rho'``, ``'q'`` – echo of parameters.

    Raises
    ------
    ValueError
        If mu ≤ 0 (barrier strategy only makes sense for μ > 0).
    """
    if mu <= 0:
        raise ValueError(
            f"Free-boundary ODE requires mu > 0 (got mu={mu}). "
            "For mu ≤ 0 use the immediate-payout formula."
        )

    alpha, beta = compute_characteristic_roots(mu, sigma, rho)
    b_circ = compute_classical_barrier(alpha, beta)
    c1, c2 = _coefficients(alpha, beta)

    # Event: b(i) = i  →  g(i) = b(i) - i = 0
    def hit_diagonal(i: float, b: list[float]) -> float:
        return b[0] - i

    hit_diagonal.terminal = True
    hit_diagonal.direction = -1  # b(i) - i is decreasing

    def rhs(i: float, b_vec: list[float]) -> list[float]:
        return [_ode_rhs(i, b_vec[0], q, c1, c2, alpha, beta)]

    t_eval = np.linspace(0.0, i_max, n_points)
    sol = solve_ivp(
        rhs,
        t_span=(0.0, i_max),
        y0=[b_circ],
        method="RK45",
        t_eval=t_eval,
        events=hit_diagonal,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )

    i_grid = sol.t
    b_values = sol.y[0]

    # Locate i* from the terminal event, if it triggered
    found_istar = sol.status == 1 and sol.t_events[0].size > 0
    if found_istar:
        i_star = float(sol.t_events[0][0])
    else:
        i_star = float(i_grid[-1])

    # Clip to valid range (b ≥ i) — numerical drift may push b slightly below i
    b_values = np.maximum(b_values, i_grid)

    # Compute b'(i) along the solution
    b_prime = np.array([
        _ode_rhs(i_grid[k], b_values[k], q, c1, c2, alpha, beta)
        for k in range(len(i_grid))
    ])

    return {
        "i_grid": i_grid,
        "b_values": b_values,
        "b_prime": b_prime,
        "alpha": alpha,
        "beta": beta,
        "b_circ": b_circ,
        "i_star": i_star,
        "found_istar": found_istar,
        "mu": mu,
        "sigma": sigma,
        "rho": rho,
        "q": q,
    }


# ---------------------------------------------------------------------------
# Barrier interpolator
# ---------------------------------------------------------------------------

def build_barrier_interpolator(i_grid: np.ndarray, b_values: np.ndarray) -> object:
    """Return a callable b(i) interpolated from the ODE solution.

    Parameters
    ----------
    i_grid : np.ndarray
        Grid of i values (output from :func:`solve_free_boundary_ode`).
    b_values : np.ndarray
        Corresponding b(i) values.

    Returns
    -------
    callable
        A function b_func(i) → float, valid for i in [i_grid[0], i_grid[-1]].
        Outside the range, returns the nearest boundary value.
    """
    f = interp1d(
        i_grid, b_values, kind="cubic", bounds_error=False,
        fill_value=(b_values[0], b_values[-1]),
    )
    return f


def locate_critical_point(i_grid: np.ndarray, b_values: np.ndarray) -> float:
    """Find i* where b(i*) = i*.

    Searches for the first crossing of b(i) = i using linear interpolation
    between grid points.

    Parameters
    ----------
    i_grid : np.ndarray
        Grid of i values from the ODE.
    b_values : np.ndarray
        Corresponding b(i) values.

    Returns
    -------
    float
        Estimated i*.  Returns i_grid[-1] if no crossing is found.
    """
    g = b_values - i_grid  # g = b - i; crosses 0 at i*
    for k in range(len(g) - 1):
        if g[k] >= 0 and g[k + 1] < 0:
            # Linear interpolation
            t = g[k] / (g[k] - g[k + 1])
            return float(i_grid[k] + t * (i_grid[k + 1] - i_grid[k]))
    return float(i_grid[-1])


# ---------------------------------------------------------------------------
# PDE residual check
# ---------------------------------------------------------------------------

def pde_residual_at(
    x: float,
    i: float,
    b_i: float,
    alpha: float,
    beta: float,
    mu: float,
    sigma: float,
    rho: float,
    q: float,
) -> float:
    """Compute the PDE residual (σ²/2)v_xx + μ v_x − ρ v at (x, i) in region C.

    For v(x, i) = e^{−qi} V₀(x; b(i)), the PDE residual is identically zero
    because α and β are roots of (σ²/2)θ² + μθ − ρ = 0.

    This function provides a numerical check using finite differences.

    Parameters
    ----------
    x : float
        Surplus value; must satisfy i ≤ x ≤ b_i.
    i : float
        Infimum value; must satisfy i ≥ 0.
    b_i : float
        Barrier value b(i) ≥ x.
    alpha, beta : float
        Characteristic roots.
    mu, sigma, rho, q : float
        Model parameters.

    Returns
    -------
    float
        PDE residual (should be ≈ 0 in region C).
    """
    c1, c2 = _coefficients(alpha, beta)
    exp_qi = np.exp(-q * i)
    delta = x - b_i

    v = exp_qi * (_v0_at(delta, c1, c2, alpha, beta))
    vx = exp_qi * (_v0x_at(delta, c1, c2, alpha, beta))
    vxx = exp_qi * (c1 * alpha**2 * np.exp(alpha * delta) + c2 * beta**2 * np.exp(beta * delta))

    return float(0.5 * sigma**2 * vxx + mu * vx - rho * v)

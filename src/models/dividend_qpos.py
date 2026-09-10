"""
Candidate value function for the dividend problem with μ > 0, q > 0.

Model Regions
-------------
The state space M = {(x, i) : x ≥ i ≥ 0} is partitioned into:

* **C** (continuation):   0 < i < i*, x < b(i).
* **D1** (action above barrier, below i*):  x ≥ b(i), i < i*.
* **D2** (action at / above i*):            x ≥ i ≥ i*.
* **diagonal**:           x = i (reflecting boundary of C).
* **boundary**:           x = 0 or (x, i) = (0, 0) (ruin).

Characteristic roots (Section 5.3 convention)
----------------------------------------------
Roots of (1/2)σ²θ² + μθ − ρ = 0:

    α = (−μ − √(μ² + 2ρσ²))/σ²   < 0,
    β = (−μ + √(μ² + 2ρσ²))/σ²   > 0.

By Vieta's formulas: α + β = −2μ/σ², αβ = −2ρ/σ².

Candidate value function v(x, i)  (equation 5.39)
--------------------------------------------------
In **C**:
    v = e^{−qi}/(α−β) · [(α/β)·e^{β(x−b(i))} − (β/α)·e^{α(x−b(i))}].

In **D1**:
    v = e^{−qi} · (x − b(i) + μ/ρ).

In **D2** (and on the diagonal for i ≥ i*):
    v = e^{−qi}·(x − i − 1/q) + (1/q + μ/ρ)·e^{−q·i*}.

Free-boundary conditions
------------------------
1. **Smooth fit** at x = b(i):   v_x(b(i)⁻, i) = e^{−qi}.
2. **Continuity** at x = b(i):   v(b(i)⁻, i) = v(b(i)⁺, i).
3. **Neumann / diagonal BC**:     v_i(i, i) = 0  for i < i*.
4. **PDE** in C:  (1/2)σ²·v_xx + μ·v_x − ρ·v = 0.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# State classification
# ---------------------------------------------------------------------------

def classify_state(
    x: float,
    i: float,
    b_func: Callable[[float], float],
    i_star: float,
) -> str:
    """Classify the state (x, i) into a model region.

    Parameters
    ----------
    x:
        Current surplus; must satisfy x ≥ i ≥ 0.
    i:
        Running infimum; must satisfy i ≥ 0.
    b_func:
        Free boundary b(i) as a callable.  Must satisfy b(i) > i for i < i*
        and b(i) = i for i ≥ i*.
    i_star:
        Threshold i* separating D1 from D2.

    Returns
    -------
    str
        One of ``'C'``, ``'D1'``, ``'D2'``, ``'diagonal'``, ``'boundary'``.

    Raises
    ------
    ValueError
        If x < i (outside the state space).
    """
    if x < i - _EPS:
        raise ValueError(f"State (x={x:.6g}, i={i:.6g}) is outside the domain x ≥ i")

    # Ruin boundary
    if x <= _EPS and i <= _EPS:
        return "boundary"

    # On the diagonal
    if abs(x - i) <= _EPS:
        return "diagonal"

    # Strict interior: x > i
    if i >= i_star - _EPS:
        return "D2"

    # i < i*, x > i
    b_i = float(b_func(i))
    if x >= b_i - _EPS:
        return "D1"

    return "C"


# ---------------------------------------------------------------------------
# Candidate value function — scalar
# ---------------------------------------------------------------------------

def candidate_value(
    x: float,
    i: float,
    b_func: Callable[[float], float],
    i_star: float,
    alpha: float,
    beta: float,
    mu: float,
    rho: float,
    q: float,
) -> float:
    """Evaluate the candidate value function v(x, i) piecewise.

    Parameters
    ----------
    x, i:
        State with x ≥ i ≥ 0.
    b_func:
        Free boundary callable b(i).
    i_star:
        Threshold i*.
    alpha:
        Negative characteristic root α < 0.
    beta:
        Positive characteristic root β > 0.
    mu:
        Drift μ > 0.
    rho:
        Discount rate ρ > 0.
    q:
        Infimum-penalty rate q > 0.

    Returns
    -------
    float
        v(x, i).
    """
    region = classify_state(x, i, b_func, i_star)

    if region == "boundary":
        return 0.0

    exp_qi = np.exp(-q * float(i))
    a_m_b = alpha - beta  # α − β < 0

    if region == "C" or (region == "diagonal" and i < i_star - _EPS):
        # v = e^{−qi}/(α−β) · [(α/β)·e^{β(x−b)} − (β/α)·e^{α(x−b)}]
        b_i = float(b_func(i))
        xi = float(x) - b_i
        val = exp_qi / a_m_b * (
            (alpha / beta) * np.exp(beta * xi) - (beta / alpha) * np.exp(alpha * xi)
        )
        return float(val)

    if region == "D1":
        b_i = float(b_func(i))
        return float(exp_qi * (float(x) - b_i + mu / rho))

    # D2 or diagonal with i ≥ i*
    exp_qi_star = np.exp(-q * float(i_star))
    return float(exp_qi * (float(x) - float(i) - 1.0 / q) + (1.0 / q + mu / rho) * exp_qi_star)


# ---------------------------------------------------------------------------
# Candidate value function — vectorized
# ---------------------------------------------------------------------------

def candidate_value_vectorized(
    x_arr: np.ndarray,
    i_arr: np.ndarray,
    b_func: Callable[[float], float],
    i_star: float,
    alpha: float,
    beta: float,
    mu: float,
    rho: float,
    q: float,
) -> np.ndarray:
    """Vectorized evaluation of v(x, i) over arrays of states.

    Parameters
    ----------
    x_arr, i_arr:
        Arrays of state values with matching shapes.
    b_func:
        Free boundary callable.
    i_star:
        Threshold i*.
    alpha, beta, mu, rho, q:
        Model parameters.

    Returns
    -------
    np.ndarray
        Array of v values with the same shape as *x_arr*.
    """
    x_arr = np.asarray(x_arr, dtype=float).ravel()
    i_arr = np.asarray(i_arr, dtype=float).ravel()
    return np.array(
        [
            candidate_value(float(x), float(i), b_func, i_star, alpha, beta, mu, rho, q)
            for x, i in zip(x_arr, i_arr)
        ]
    )


# ---------------------------------------------------------------------------
# PDE residual check
# ---------------------------------------------------------------------------

def verify_pde_residual(
    x: float,
    i: float,
    b_func: Callable[[float], float],
    b_deriv: Callable[[float], float],
    i_star: float,
    alpha: float,
    beta: float,
    mu: float,
    sigma: float,
    rho: float,
    q: float,
    h: float = 1e-5,
) -> dict:
    """Verify the PDE (1/2)σ²v_xx + μv_x − ρv = 0 in region C numerically.

    Uses centred finite differences:

        v_x  ≈ [v(x+h, i) − v(x−h, i)] / (2h),
        v_xx ≈ [v(x+h, i) − 2v(x, i) + v(x−h, i)] / h².

    Parameters
    ----------
    x, i:
        Test point, expected to lie in region C.
    b_func:
        Free boundary callable.
    b_deriv:
        Derivative b'(i) (used only for region classification, not in FD).
    i_star:
        Threshold i*.
    alpha, beta, mu, sigma, rho, q:
        Model parameters.
    h:
        Finite-difference step.  Default 1 × 10⁻⁵.

    Returns
    -------
    dict
        Keys:

        * ``'pde_residual'`` – |(1/2)σ²v_xx + μv_x − ρv|.
        * ``'region'``       – classified region of (x, i).
        * ``'passed'``       – True if residual < 1 × 10⁻⁴.
    """
    region = classify_state(x, i, b_func, i_star)

    def v(xi: float) -> float:
        return candidate_value(xi, i, b_func, i_star, alpha, beta, mu, rho, q)

    v0 = v(x)
    vp = v(x + h)
    vm = v(x - h)

    v_x = (vp - vm) / (2.0 * h)
    v_xx = (vp - 2.0 * v0 + vm) / (h**2)

    residual = abs(0.5 * sigma**2 * v_xx + mu * v_x - rho * v0)

    return {
        "pde_residual": residual,
        "region": region,
        "passed": residual < 1e-4,
    }


# ---------------------------------------------------------------------------
# Smooth-fit condition
# ---------------------------------------------------------------------------

def verify_smooth_fit(
    i_val: float,
    b_func: Callable[[float], float],
    b_deriv: Callable[[float], float],
    alpha: float,
    beta: float,
    mu: float,
    sigma: float,
    rho: float,
    q: float,
    h: float = 1e-5,
) -> dict:
    """Verify the smooth-fit and continuity conditions at the free boundary.

    At x = b(i):

    * **Continuity**: v(b(i)⁻, i) = v(b(i)⁺, i).
    * **Smooth fit**: v_x(b(i)⁻, i) = e^{−qi}.

    Numerical approximations (from the interior of C):

        continuity: |v(b−h, i) − v(b+h, i)|  (should be ≈ 0),
        v_x        ≈ [v(b−h, i) − v(b−3h, i)] / (2h).

    Parameters
    ----------
    i_val:
        Fixed i level; must satisfy i_val < i_star (so b(i) is above i_val).
    b_func:
        Free boundary callable.
    b_deriv:
        Derivative b'(i).
    alpha, beta, mu, sigma, rho, q:
        Model parameters.
    h:
        Finite-difference step.  Default 1 × 10⁻⁵.

    Returns
    -------
    dict
        Keys:

        * ``'smooth_fit_error'`` – |v_x(b(i)⁻, i) − e^{−qi}|.
        * ``'continuity_error'`` – |v(b⁻, i) − v(b⁺, i)|.
        * ``'passed'``           – True if both errors < 1 × 10⁻⁴.
    """
    b_i = float(b_func(i_val))
    i_star_placeholder = b_i + 1.0  # ensure we stay in C / D1, not D2

    def v(xi: float, i: float) -> float:
        return candidate_value(
            xi, i, b_func, i_star_placeholder, alpha, beta, mu, rho, q
        )

    # Continuity: evaluate on both sides of the barrier
    v_left = v(b_i - h, i_val)    # in C
    v_right = v(b_i + h, i_val)   # in D1
    continuity_error = abs(v_left - v_right)

    # Smooth fit: centred difference well inside C
    # Points b−h and b−3h are both in C for small h
    v_x_approx = (v(b_i - h, i_val) - v(b_i - 3.0 * h, i_val)) / (2.0 * h)
    expected_v_x = np.exp(-q * i_val)
    smooth_fit_error = abs(v_x_approx - expected_v_x)

    passed = smooth_fit_error < 1e-4 and continuity_error < 1e-4

    return {
        "smooth_fit_error": smooth_fit_error,
        "continuity_error": continuity_error,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Diagonal Neumann boundary condition
# ---------------------------------------------------------------------------

def verify_diagonal_bc(
    i_val: float,
    b_func: Callable[[float], float],
    i_star: float,
    alpha: float,
    beta: float,
    mu: float,
    sigma: float,
    rho: float,
    q: float,
    h: float = 1e-5,
) -> dict:
    """Verify the Neumann condition v_i(i, i) = 0 at the diagonal boundary.

    The free boundary b(i) is determined by requiring that on the diagonal
    x = i (the reflecting boundary of C):

        ∂v/∂i (i, i) = 0.

    This is verified numerically using a backward finite difference in i
    (backward since increasing i above x = i would leave the domain):

        v_i(i, i) ≈ [v(i, i) − v(i, i − h)] / h.

    Parameters
    ----------
    i_val:
        Diagonal test point x = i = i_val; must satisfy 0 < i_val < i*.
    b_func:
        Free boundary callable; must satisfy b(i_val) > i_val.
    i_star:
        Threshold i*.
    alpha, beta, mu, sigma, rho, q:
        Model parameters.
    h:
        Finite-difference step.  Default 1 × 10⁻⁵.

    Returns
    -------
    dict
        Keys:

        * ``'diagonal_bc_error'`` – |v_i(i, i)| via backward difference.
        * ``'passed'``            – True if error < 1 × 10⁻⁴.
    """
    assert i_val > _EPS, "i_val must be strictly positive"
    assert i_val < i_star - _EPS, "i_val must satisfy i_val < i_star"
    assert float(b_func(i_val)) > i_val + _EPS, "b(i_val) must exceed i_val"

    def v(xi: float, ii: float) -> float:
        return candidate_value(xi, ii, b_func, i_star, alpha, beta, mu, rho, q)

    # Backward difference in i (x held fixed at i_val; i decreases by h)
    # v(i_val, i_val - h) has x = i_val > i_val - h = i_new → valid interior state
    v_diag = v(i_val, i_val)
    v_diag_m = v(i_val, i_val - h)

    v_i_approx = (v_diag - v_diag_m) / h

    return {
        "diagonal_bc_error": abs(v_i_approx),
        "passed": abs(v_i_approx) < 1e-4,
    }

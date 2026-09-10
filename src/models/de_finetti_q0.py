"""
Classical De Finetti dividend problem with q = 0.

Model
-----
The surplus process under control D is

    X_t = x + μ t + σ W_t − D_t,

with ruin time τ₀ = inf{t : X_t ≤ 0}.  The objective is

    V₀(x) = sup_D E_x[∫₀^{τ₀} e^{−ρ t} dD_t].

Characteristic equation
-----------------------
The ODE (1/2)σ² θ² + μ θ − ρ = 0 has two real roots of opposite sign (when
ρ > 0, σ > 0):

    α = (−μ − √(μ² + 2ρσ²)) / σ²   < 0,
    β = (−μ + √(μ² + 2ρσ²)) / σ²   > 0.

By Vieta's formulas: α + β = −2μ/σ², αβ = −2ρ/σ².

Optimal barrier b∘
------------------
The condition V₀(0) = 0 determines the barrier:

    b∘ = log(β²/α²) / (α − β)
       = 2 log(|α|/β) / (β − α).

Note on sign convention
~~~~~~~~~~~~~~~~~~~~~~~
The denominator is (α − β) < 0, **not** (β − α).  With μ > 0 we have
|α| > β so log(β²/α²) < 0, and the ratio is positive.  Substituting
β − α in the denominator (the form that appears in some references that
use sign-flipped roots) produces an equivalent expression with the sign of
the numerator also flipped: b∘ = log(α²/β²) / (β − α).

Value function (μ > 0)
----------------------
For 0 ≤ x ≤ b∘:

    V₀(x) = −β / (α(α−β)) · exp(α(x−b∘))
           + α / (β(α−β)) · exp(β(x−b∘)).

For x ≥ b∘: V₀(x) = x − b∘ + μ/ρ.
For x ≤ 0:  V₀(x) = 0.

For μ ≤ 0 the optimal barrier is b∘ ≤ 0 (pay out immediately):
V₀(x) = x  for x ≥ 0.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Characteristic roots
# ---------------------------------------------------------------------------

def compute_characteristic_roots(
    mu: float, sigma: float, rho: float
) -> tuple[float, float]:
    """Compute the characteristic roots of (1/2)σ²θ² + μθ − ρ = 0.

    Parameters
    ----------
    mu:
        Drift coefficient μ (any sign).
    sigma:
        Diffusion coefficient σ > 0.
    rho:
        Discount rate ρ > 0.

    Returns
    -------
    tuple[float, float]
        ``(alpha, beta)`` with alpha < 0 < beta.

    Raises
    ------
    ValueError
        If ``sigma <= 0`` or ``rho <= 0``.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if rho <= 0:
        raise ValueError(f"rho must be positive, got {rho}")

    discriminant = mu**2 + 2.0 * rho * sigma**2
    sqrt_disc = np.sqrt(discriminant)

    alpha = (-mu - sqrt_disc) / sigma**2  # always negative
    beta = (-mu + sqrt_disc) / sigma**2   # always positive

    assert alpha < 0, f"Expected alpha < 0, got {alpha}"
    assert beta > 0, f"Expected beta > 0, got {beta}"

    return float(alpha), float(beta)


# ---------------------------------------------------------------------------
# Classical barrier
# ---------------------------------------------------------------------------

def compute_classical_barrier(alpha: float, beta: float) -> float:
    """Compute the optimal dividend barrier b∘ for the q = 0 De Finetti problem.

    Derived from the boundary condition V₀(0) = 0, which yields:

        β² exp(−α b∘) = α² exp(−β b∘)
        ⟹  log(β²/α²) = (α − β) b∘
        ⟹  b∘ = log(β²/α²) / (α − β).

    An equivalent form avoiding cancellation for large |α|:

        b∘ = 2 log(|α|/β) / (β − α).

    Parameters
    ----------
    alpha:
        Negative characteristic root α < 0.
    beta:
        Positive characteristic root β > 0.

    Returns
    -------
    float
        Barrier b∘.  Positive when μ > 0; zero when μ = 0; negative when
        μ < 0 (indicating immediate payout is optimal).
    """
    assert alpha < 0, f"alpha must be negative, got {alpha}"
    assert beta > 0, f"beta must be positive, got {beta}"

    # Use the numerically stable form: 2 log(|α|/β) / (β − α).
    # When μ > 0: |α| > β → log > 0, β − α > 0 → b∘ > 0.
    # When μ = 0: |α| = β → log = 0 → b∘ = 0.
    # When μ < 0: |α| < β → log < 0, β − α > 0 → b∘ < 0.
    log_ratio = 2.0 * np.log(abs(alpha) / beta)  # = log(α²/β²) = −log(β²/α²)
    b_circ = log_ratio / (beta - alpha)            # equivalent to log(β²/α²)/(α−β)
    return float(b_circ)


# ---------------------------------------------------------------------------
# Value function
# ---------------------------------------------------------------------------

def value_function_q0(
    x: float,
    b_circ: float,
    alpha: float,
    beta: float,
    mu: float,
    rho: float,
) -> float:
    """Evaluate the q = 0 De Finetti value function V₀(x).

    Parameters
    ----------
    x:
        Current surplus level.
    b_circ:
        Optimal barrier from :func:`compute_classical_barrier`.
    alpha:
        Negative characteristic root.
    beta:
        Positive characteristic root.
    mu:
        Drift μ.
    rho:
        Discount rate ρ > 0.

    Returns
    -------
    float
        V₀(x).
    """
    if mu <= 0.0:
        # Optimal policy is immediate payout; value equals current surplus.
        return float(max(x, 0.0))

    if x <= 0.0:
        return 0.0

    if x >= b_circ:
        # Linear region: x − b∘ + μ/ρ
        return float(x - b_circ + mu / rho)

    # Sub-barrier region: combination of exponentials
    # V₀(x) = −β/(α(α−β)) · e^{α(x−b∘)} + α/(β(α−β)) · e^{β(x−b∘)}
    a_m_b = alpha - beta  # α − β < 0
    c1 = -beta / (alpha * a_m_b)   # > 0 (negative/negative/negative = positive)
    c2 = alpha / (beta * a_m_b)    # > 0

    val = c1 * np.exp(alpha * (x - b_circ)) + c2 * np.exp(beta * (x - b_circ))
    return float(val)


def value_function_q0_vectorized(
    x_arr: np.ndarray, params: dict
) -> np.ndarray:
    """Vectorized evaluation of V₀ over an array of surplus values.

    Parameters
    ----------
    x_arr:
        1-D array of surplus values.
    params:
        Dictionary with keys ``'mu'``, ``'sigma'``, ``'rho'``.

    Returns
    -------
    np.ndarray
        Array of V₀ values with the same shape as *x_arr*.
    """
    mu = float(params["mu"])
    sigma = float(params["sigma"])
    rho = float(params["rho"])

    alpha, beta = compute_characteristic_roots(mu, sigma, rho)
    b_circ = compute_classical_barrier(alpha, beta)

    return np.array(
        [value_function_q0(float(xi), b_circ, alpha, beta, mu, rho) for xi in x_arr]
    )


# ---------------------------------------------------------------------------
# Parameter bundle
# ---------------------------------------------------------------------------

def compute_params(mu: float, sigma: float, rho: float) -> dict:
    """Compute and bundle all model parameters.

    Parameters
    ----------
    mu:
        Drift coefficient.
    sigma:
        Diffusion coefficient (> 0).
    rho:
        Discount rate (> 0).

    Returns
    -------
    dict
        Keys:

        * ``'alpha'``      – negative characteristic root.
        * ``'beta'``       – positive characteristic root.
        * ``'b_circ'``     – optimal barrier (may be ≤ 0 when μ ≤ 0).
        * ``'mu'``         – drift (echo).
        * ``'sigma'``      – diffusion (echo).
        * ``'rho'``        – discount rate (echo).
        * ``'immediate_optimal'`` – True when b∘ ≤ 0 (immediate payout optimal).
        * ``'mu_over_rho'``       – μ/ρ (linear-region intercept offset).
    """
    alpha, beta = compute_characteristic_roots(mu, sigma, rho)
    b_circ = compute_classical_barrier(alpha, beta)

    return {
        "alpha": alpha,
        "beta": beta,
        "b_circ": b_circ,
        "mu": mu,
        "sigma": sigma,
        "rho": rho,
        "immediate_optimal": b_circ <= 0.0,
        "mu_over_rho": mu / rho,
    }

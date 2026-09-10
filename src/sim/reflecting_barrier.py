"""Monte Carlo simulation for the classical De Finetti problem (q = 0).

The surplus process under a fixed-barrier strategy at level b is simulated as

    X_{t+dt} = X_t + μ dt + σ √dt Z_t − ΔD_t,

where ΔD_t = max(0, X_t − b) keeps X at or below b (instantaneous reflection
downward at b).  Ruin is the first passage below 0.

Objective:   V₀(x) = E_x[∫₀^{τ₀} e^{−ρt} dD_t]
"""

from __future__ import annotations

import numpy as np


def simulate_barrier_strategy(
    x0: float,
    b_circ: float,
    mu: float,
    sigma: float,
    rho: float,
    n_paths: int = 5_000,
    dt: float = 0.005,
    T_max: float = 100.0,
    seed: int = 42,
) -> dict:
    """Estimate V₀(x₀) via Monte Carlo under the fixed-barrier strategy.

    At each Euler step the surplus is pushed down to b_circ whenever it
    exceeds b_circ, and the discounted amount of that push is accumulated as
    a dividend payment.  Paths that cross zero are counted as ruin.

    Parameters
    ----------
    x0 : float
        Starting surplus level x₀ ≥ 0.
    b_circ : float
        Barrier level b∘ > 0.
    mu : float
        Drift coefficient μ.
    sigma : float
        Diffusion coefficient σ > 0.
    rho : float
        Discount rate ρ > 0.
    n_paths : int
        Number of Monte Carlo paths.
    dt : float
        Euler time step.
    T_max : float
        Maximum simulation horizon (ruin counts as zero beyond T_max).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Keys:

        * ``'mean'``        – sample mean of discounted dividends.
        * ``'std'``         – sample standard deviation.
        * ``'se'``          – standard error (std / √n_paths).
        * ``'ci_low'``      – mean − 1.96 × se.
        * ``'ci_high'``     – mean + 1.96 × se.
        * ``'ruin_prob'``   – fraction of paths that ruined.
        * ``'n_paths'``     – number of paths.
        * ``'path_values'`` – 1-D array of per-path discounted dividend sums.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if rho <= 0:
        raise ValueError(f"rho must be positive, got {rho}")
    if b_circ <= 0:
        raise ValueError(f"b_circ must be positive, got {b_circ}")

    rng = np.random.default_rng(seed)
    n_steps = int(T_max / dt)
    sqrt_dt = np.sqrt(dt)
    discount_step = np.exp(-rho * dt)

    path_values = np.zeros(n_paths)
    ruin_count = 0

    X = np.full(n_paths, float(x0))
    disc = np.ones(n_paths)          # running discount factor e^{-ρt}
    alive = np.ones(n_paths, dtype=bool)

    for _ in range(n_steps):
        dW = rng.standard_normal(n_paths) * sqrt_dt
        X[alive] += mu * dt + sigma * dW[alive]

        # Dividend payout: push down to b_circ
        above = alive & (X > b_circ)
        if above.any():
            div = X[above] - b_circ
            path_values[above] += disc[above] * div
            X[above] = b_circ

        # Ruin check
        ruined = alive & (X <= 0.0)
        alive[ruined] = False
        ruin_count += int(ruined.sum())

        # Update discount
        disc[alive] *= discount_step

        if not alive.any():
            break

    mean = float(np.mean(path_values))
    std = float(np.std(path_values, ddof=1))
    se = std / np.sqrt(n_paths)

    return {
        "mean": mean,
        "std": std,
        "se": se,
        "ci_low": mean - 1.96 * se,
        "ci_high": mean + 1.96 * se,
        "ruin_prob": ruin_count / n_paths,
        "n_paths": n_paths,
        "path_values": path_values,
    }


def simulate_immediate_payout(
    x0: float,
    mu: float = 0.0,
    sigma: float = 1.0,
    rho: float = 0.1,
    n_paths: int = 5_000,
    dt: float = 0.005,
    T_max: float = 100.0,
    seed: int = 42,
) -> float:
    """Evaluate the immediate-payout value for μ ≤ 0 (or any x₀).

    When the optimal strategy is to pay x₀ immediately at t = 0, the value
    is simply x₀ (discount factor = 1 at t = 0).  This function returns
    x₀ directly without simulation, for compatibility with test interfaces.

    Parameters
    ----------
    x0 : float
        Current surplus level.
    mu, sigma, rho, n_paths, dt, T_max, seed : ignored
        Kept for a uniform function signature.

    Returns
    -------
    float
        x₀, the value of the immediate-payout strategy.
    """
    return float(x0)


def simulate_grid(
    x_grid: np.ndarray,
    b_circ: float,
    mu: float,
    sigma: float,
    rho: float,
    n_paths: int = 5_000,
    dt: float = 0.005,
    T_max: float = 100.0,
    seed: int = 42,
) -> dict:
    """Run :func:`simulate_barrier_strategy` for each x in *x_grid*.

    Parameters
    ----------
    x_grid : np.ndarray
        Array of starting surplus values x₀ ≥ 0.
    b_circ, mu, sigma, rho, n_paths, dt, T_max : see :func:`simulate_barrier_strategy`.
    seed : int
        Base random seed; each x₀ uses seed + index for independence.

    Returns
    -------
    dict
        Keys ``'means'``, ``'stds'``, ``'ci_low'``, ``'ci_high'``, each a
        1-D array aligned with *x_grid*.
    """
    means, stds, ci_low, ci_high = [], [], [], []
    for k, x0 in enumerate(x_grid):
        if mu <= 0:
            v = float(x0)
            means.append(v); stds.append(0.0)
            ci_low.append(v); ci_high.append(v)
            continue
        res = simulate_barrier_strategy(
            x0, b_circ, mu, sigma, rho,
            n_paths=n_paths, dt=dt, T_max=T_max, seed=seed + k,
        )
        means.append(res["mean"])
        stds.append(res["std"])
        ci_low.append(res["ci_low"])
        ci_high.append(res["ci_high"])

    return {
        "means": np.array(means),
        "stds": np.array(stds),
        "ci_low": np.array(ci_low),
        "ci_high": np.array(ci_high),
    }

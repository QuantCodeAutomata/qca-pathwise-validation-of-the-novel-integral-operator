"""Monte Carlo simulation for the infimum-dependent dividend problem (q > 0).

The controlled surplus process is

    X_t = x + μt + σW_t − D_t,
    I_t = i ∧ inf_{0≤s≤t} X_s^D.

The optimal strategy uses a moving barrier b(I_t) that depends on the current
running infimum.  Dividends are paid to keep X_t ≤ b(I_t), discounted by
e^{−ρt − q I_t}.

Objective:

    v(x, i) = E[∫₀^{τ₀} e^{−ρt − q I_t} dD_t | X₀=x, I₀=i].

The Euler–Maruyama scheme with time step dt is used throughout.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def simulate_moving_barrier(
    x0: float,
    i0: float,
    b_func: Callable[[float], float],
    mu: float,
    sigma: float,
    rho: float,
    q: float,
    n_paths: int = 5_000,
    dt: float = 0.005,
    T_max: float = 100.0,
    seed: int = 42,
) -> dict:
    """Estimate v(x₀, i₀) via Monte Carlo under the moving-barrier strategy.

    At each Euler step the surplus is reflected down to the current barrier
    b(I_t) whenever X_t > b(I_t).  The discounted dividend payment is
    accumulated with discount factor e^{−ρt − q I_t}.

    Parameters
    ----------
    x0 : float
        Starting surplus level x₀ ≥ i₀ ≥ 0.
    i0 : float
        Starting infimum level i₀ ≥ 0.
    b_func : callable
        Moving barrier b(i) as a function of the current infimum.
        Must return b(i) ≥ i for i < i*.
    mu : float
        Drift coefficient μ.
    sigma : float
        Diffusion coefficient σ > 0.
    rho : float
        Discount rate ρ > 0.
    q : float
        Infimum-penalty rate q > 0.
    n_paths : int
        Number of Monte Carlo paths.
    dt : float
        Euler time step.
    T_max : float
        Maximum simulation horizon.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Keys:

        * ``'mean'``        – sample mean of discounted dividends.
        * ``'std'``         – sample standard deviation.
        * ``'se'``          – standard error.
        * ``'ci_low'``      – mean − 1.96 × se.
        * ``'ci_high'``     – mean + 1.96 × se.
        * ``'ruin_prob'``   – fraction of paths that reached ruin (X ≤ 0).
        * ``'n_paths'``     – number of paths.
        * ``'path_values'`` – 1-D array of per-path discounted dividend sums.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(T_max / dt)
    sqrt_dt = np.sqrt(dt)

    path_values = np.zeros(n_paths)
    ruin_count = 0

    X = np.full(n_paths, float(x0))
    I = np.full(n_paths, float(i0))
    disc = np.ones(n_paths)   # e^{-rho*t - q*I_t}; start with e^{-q*i0}
    disc *= np.exp(-q * i0)
    disc_step = np.exp(-rho * dt)
    alive = np.ones(n_paths, dtype=bool)

    for _ in range(n_steps):
        dW = rng.standard_normal(n_paths) * sqrt_dt
        X[alive] += mu * dt + sigma * dW[alive]

        # Update running infimum and adjust discount when I decreases
        I_new = np.minimum(I, X)
        delta_I = I - I_new   # ≥ 0

        # Update discount for infimum change: disc *= e^{-q * delta_I}
        disc[alive] *= np.exp(-q * delta_I[alive])
        I = I_new

        # Dividend payout: push down to b(I_t) when X > b(I_t)
        b_vals = np.array([float(b_func(float(ii))) for ii in I])
        above = alive & (X > b_vals)
        if above.any():
            div = X[above] - b_vals[above]
            path_values[above] += disc[above] * div
            X[above] = b_vals[above]

        # Ruin check
        ruined = alive & (X <= 0.0)
        alive[ruined] = False
        ruin_count += int(ruined.sum())

        # Time discount step
        disc[alive] *= disc_step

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


def simulate_fixed_barrier_with_infimum(
    x0: float,
    i0: float,
    b_circ: float,
    mu: float,
    sigma: float,
    rho: float,
    q: float,
    n_paths: int = 5_000,
    dt: float = 0.005,
    T_max: float = 100.0,
    seed: int = 42,
) -> dict:
    """Estimate the value under a suboptimal fixed-barrier strategy.

    Uses the fixed barrier b_circ (independent of the infimum), as a
    benchmark to compare against the optimal moving barrier.

    Parameters
    ----------
    x0, i0 : float
        Starting surplus and infimum.
    b_circ : float
        Fixed barrier level.
    mu, sigma, rho, q, n_paths, dt, T_max, seed : see :func:`simulate_moving_barrier`.

    Returns
    -------
    dict
        Same keys as :func:`simulate_moving_barrier`.
    """
    def b_func(i: float) -> float:
        return b_circ

    return simulate_moving_barrier(
        x0, i0, b_func, mu, sigma, rho, q,
        n_paths=n_paths, dt=dt, T_max=T_max, seed=seed,
    )


def sample_paths(
    x0: float,
    i0: float,
    b_func: Callable[[float], float],
    mu: float,
    sigma: float,
    n_sample: int = 5,
    n_steps: int = 2_000,
    dt: float = 0.005,
    seed: int = 0,
) -> list[dict]:
    """Generate sample paths of (X_t, I_t) under the moving barrier.

    Parameters
    ----------
    x0, i0 : float
        Initial state.
    b_func : callable
        Barrier function b(i).
    mu, sigma : float
        Drift and diffusion.
    n_sample : int
        Number of sample paths.
    n_steps : int
        Number of Euler steps per path.
    dt : float
        Time step.
    seed : int
        Random seed.

    Returns
    -------
    list[dict]
        Each dict contains ``'t'``, ``'X'``, ``'I'`` as 1-D arrays of
        length n_steps + 1.
    """
    rng = np.random.default_rng(seed)
    sqrt_dt = np.sqrt(dt)
    paths = []

    for _ in range(n_sample):
        t_arr = np.zeros(n_steps + 1)
        X_arr = np.zeros(n_steps + 1)
        I_arr = np.zeros(n_steps + 1)
        X_arr[0] = x0
        I_arr[0] = i0

        X, I = float(x0), float(i0)
        alive = True
        for k in range(n_steps):
            t_arr[k + 1] = (k + 1) * dt
            if not alive:
                X_arr[k + 1] = 0.0
                I_arr[k + 1] = I
                continue
            dW = rng.standard_normal() * sqrt_dt
            X += mu * dt + sigma * dW
            I = min(I, X)
            b_i = float(b_func(I))
            if X > b_i:
                X = b_i
            if X <= 0:
                alive = False
                X = 0.0
            X_arr[k + 1] = X
            I_arr[k + 1] = I

        paths.append({"t": t_arr, "X": X_arr, "I": I_arr})

    return paths

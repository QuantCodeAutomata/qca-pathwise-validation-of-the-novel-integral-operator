# Pathwise Validation of Novel Integral Operators for Singular Control with Running Infimum

A Python scientific-computing project that implements and validates the novel **diamond (◇)** and **box (□)** pathwise integral operators for singular dividend-control problems with running-infimum-sensitive discounting, as introduced in the De Finetti optimal-dividend literature.

---

## Project Structure

```
.
├── data/                          # (empty) — all experiments use synthetic data
├── src/
│   ├── operators/
│   │   ├── singular_control_integrals.py   # Core ◇ and □ operator implementations
│   │   └── supremum_transform.py           # Infimum ↔ supremum sign transformation
│   ├── models/
│   │   ├── de_finetti_q0.py                # Classical q=0 De Finetti benchmark
│   │   ├── dividends_mu_nonpos_qpos.py     # μ≤0, q>0 immediate-payout model
│   │   └── dividend_qpos.py                # μ>0, q>0 piecewise value function
│   ├── solvers/
│   │   └── free_boundary.py                # Free-boundary ODE b'(i)=B(b,i), i* locator
│   ├── sim/
│   │   ├── reflecting_barrier.py           # Constant-barrier reflected simulator
│   │   └── moving_reflection.py            # State-dependent moving-boundary simulator
│   └── analysis/
│       ├── small_q_limit.py                # Small-q convergence analysis
│       └── plotting.py                     # Shared plotting utilities
├── exp/
│   ├── exp_1_operator_validation.py        # Exp 1: ◇ and □ operator unit validation
│   ├── exp_2_q0_benchmark.py               # Exp 2: Classical q=0 De Finetti benchmark
│   ├── exp_3_mu_nonpos_qpos.py             # Exp 3: μ≤0, q>0 immediate-payout
│   ├── exp_4_main_replication.py           # Exp 4: Main μ>0, q>0 replication
│   ├── exp_5_small_q_convergence.py        # Exp 5: Small-q convergence study
│   └── exp_6_supremum_transform.py         # Exp 6: Sign-transformation validation
├── tests/
│   ├── test_operators.py
│   ├── test_de_finetti_q0.py
│   ├── test_dividends_mu_nonpos_qpos.py
│   ├── test_free_boundary.py
│   ├── test_small_q_limit.py
│   └── test_supremum_transform.py
├── results/
│   ├── RESULTS.md                          # Full experiment findings and metrics
│   ├── exp1_results.json
│   ├── exp2_results.json  exp2_set*.png
│   ├── exp3_results.json
│   ├── exp4_results.json  exp4_*.png
│   ├── exp5_results.json  exp5_convergence.png
│   └── exp6_results.json
├── AGENTS.md
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Mathematical Background

The project studies the **optimal dividend problem with running-infimum-sensitive discounting**:

$$J_{x,i}(D) = \mathbb{E}\!\left[\int_0^{\tau_0^D} e^{-\rho t - q I_t^D}\; \diamond\, dD_t\right]$$

where:
- $X_t^D = x + \mu t + \sigma W_t - D_t$ is the controlled surplus process
- $I_t^D = i \wedge \inf_{s\le t} X_s^D$ is the running infimum of the controlled surplus
- $D_t$ is a non-decreasing singular control (dividend strategy)
- $\tau_0^D = \inf\{t \ge 0: X_t^D \le 0\}$ is the ruin time

The **diamond operator** $\diamond$ accounts for the jump geometry along horizontal and diagonal path segments when a control jump $\Delta D_t$ occurs:
- **Scenario (a):** $X_{t-} > I_{t-}$ and $\Delta D \le X_{t-} - I_{t-}$: horizontal motion only
- **Scenario (b):** $X_{t-} = I_{t-}$: diagonal motion along the boundary
- **Scenario (c):** $X_{t-} > I_{t-}$ and $\Delta D > X_{t-} - I_{t-}$: hockey-stick (horizontal then diagonal)

---

## Experiments

| # | Title | Key Result |
|---|---|---|
| 1 | Operator validation | ◇ and □ exact at machine precision for all scenarios |
| 2 | Classical q=0 benchmark | MC vs. analytical De Finetti matches within 1 SE |
| 3 | μ≤0, q>0 immediate payout | V(x,i)=e^{-qi}(x-i)+{(1-e^{-qi})}/q, error < 1.78e-15 |
| 4 | μ>0, q>0 main replication | b(i) strictly decreasing, i* unique, PDE residual < 1.5e-6 |
| 5 | Small-q convergence | Rate ≈ O(q^{0.82}), numerically stable down to q=1e-6 |
| 6 | Supremum transformation | 15/15 equivalence tests pass with 0 error |

Full metrics in [`results/RESULTS.md`](results/RESULTS.md).

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running

```bash
# Run all experiments
python exp/exp_1_operator_validation.py
python exp/exp_2_q0_benchmark.py
python exp/exp_3_mu_nonpos_qpos.py
python exp/exp_4_main_replication.py
python exp/exp_5_small_q_convergence.py
python exp/exp_6_supremum_transform.py

# Run test suite
pytest tests/ -v
```

---

## Test Results

```
61 passed in 1.82s
```

---

## Key Findings

1. The novel ◇ operator correctly decomposes jump contributions into horizontal and diagonal segments across all three geometric scenarios, with errors at floating-point precision.
2. For μ≤0 and q>0, immediate full payout is optimal; the formula V(x,i) = e^{−qi}(x−i) + (1−e^{−qi})/q is numerically stable even for small q.
3. For μ>0 and q>0, the free boundary b(i) is uniquely determined by the ODE with b(0)=b∘, and the piecewise value function satisfies PDE and free-boundary conditions to numerical precision.
4. As q→0⁺, b(i;q)→b∘ uniformly with convergence rate ≈ O(q^{0.82}), confirming the small-q limit claim.
5. The sign transformation Y=−X, S=−I connecting infimum and supremum formulations is computationally exact.

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/01a089e7-9d57-7830-89a8-034578ca6351--on-the-singular-control-of-a-diffusion-and-its-running-infimum-or-supremum)) · **Paper:** [arXiv:2501.17577](https://arxiv.org/abs/2501.17577v3) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).

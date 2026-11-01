"""Compare plain, antithetic and control-variate Monte Carlo.

N = 100,000. Seeds: plain 3, antithetic 4, control variate 5.
Hull inputs: S = 42, T = 0.5, r = 0.10, sigma = 0.20, q = 0; K = 40 and 50.
"""
import numpy as np

from optlib.monte_carlo import _payoff, mc_european, simulate_terminal

S, T, r, sigma = 42.0, 0.5, 0.10, 0.20
N = 100_000
discount = np.exp(-r * T)

for K in (40.0, 50.0):
    for option_type in ("call", "put"):
        args = dict(S=S, K=K, T=T, r=r, sigma=sigma, option_type=option_type, n_paths=N)
        _, se_plain = mc_european(**args, rng=np.random.default_rng(3))
        _, se_anti = mc_european(**args, rng=np.random.default_rng(4), antithetic=True)
        _, se_cv = mc_european(**args, rng=np.random.default_rng(5), control_variate=True)

        # Correlation between payoff and control, on the control variate's own paths
        S_T = simulate_terminal(S, T, r, sigma, 0.0, N, np.random.default_rng(5))
        rho = np.corrcoef(discount * _payoff(S_T, K, option_type), discount * S_T)[0, 1]

        print(f"K={K:.0f} {option_type}: SE plain {se_plain:.5f} | "
              f"antithetic {se_anti:.5f} (x{(se_plain / se_anti) ** 2:.2f}) | "
              f"control {se_cv:.5f} (x{(se_plain / se_cv) ** 2:.2f}) | "
              f"rho {rho:.3f}, predicted x{1 / (1 - rho ** 2):.2f}")
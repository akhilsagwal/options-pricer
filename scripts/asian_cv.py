"""Measure the European-option control variate for the Asian call.

N = 100,000 paths, 50 averaging dates. Seeds: plain 6, control variate 7.
Hull inputs: S = 42, K = 40, T = 0.5, r = 0.10, sigma = 0.20, q = 0.
"""
import numpy as np

from optlib.black_scholes import bs_price
from optlib.exotics import mc_asian, simulate_paths
from optlib.monte_carlo import _payoff

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20
N, n_steps = 100_000, 50
discount = np.exp(-r * T)

price_plain, se_plain = mc_asian(S, K, T, r, sigma, n_steps=n_steps, n_paths=N,
                                 rng=np.random.default_rng(6))
price_cv, se_cv = mc_asian(S, K, T, r, sigma, n_steps=n_steps, n_paths=N,
                           rng=np.random.default_rng(7), control_variate=True)

# Rebuild the control-variate run's paths (same seed) to measure correlations
paths = simulate_paths(S, T, r, sigma, 0.0, n_steps, N, np.random.default_rng(7))
asian = discount * _payoff(paths.mean(axis=1), K, "call")
european = discount * _payoff(paths[:, -1], K, "call")
stock = discount * paths[:, -1]
rho_european = np.corrcoef(asian, european)[0, 1]
rho_stock = np.corrcoef(asian, stock)[0, 1]

print(f"Asian call: plain {price_plain:.4f} (SE {se_plain:.5f}), "
      f"control variate {price_cv:.4f} (SE {se_cv:.5f})")
print(f"European call (Black-Scholes): {bs_price(S, K, T, r, sigma):.4f}")
print(f"Measured variance reduction factor: x{(se_plain / se_cv) ** 2:.2f}")
print(f"rho with European control: {rho_european:.3f}, "
      f"predicted x{1 / (1 - rho_european ** 2):.2f}")
print(f"rho with stock control:    {rho_stock:.3f}, "
      f"predicted x{1 / (1 - rho_stock ** 2):.2f}")
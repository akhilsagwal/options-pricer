"""Delta of a European call by bump-and-reprice: independent vs shared random numbers.

Hull inputs, h = 0.5, N = 100,000 paths, 20 repeats of each method.
"""
import numpy as np

from optlib.black_scholes import bs_delta
from optlib.monte_carlo import mc_european

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20
N, h, n_runs = 100_000, 0.5, 20
exact = bs_delta(S, K, T, r, sigma)


def price(s, rng):
    return mc_european(s, K, T, r, sigma, n_paths=N, rng=rng)[0]


independent, shared = [], []
for run in range(n_runs):
    # Different random numbers for the up and down runs
    up = price(S + h, np.random.default_rng(2 * run))
    down = price(S - h, np.random.default_rng(2 * run + 1))
    independent.append((up - down) / (2 * h))
    # The same random numbers for both runs
    up = price(S + h, np.random.default_rng(run))
    down = price(S - h, np.random.default_rng(run))
    shared.append((up - down) / (2 * h))

print(f"exact delta {exact:.4f}")
print(f"different numbers: mean {np.mean(independent):.4f}, spread {np.std(independent, ddof=1):.4f}")
print(f"same numbers:      mean {np.mean(shared):.4f}, spread {np.std(shared, ddof=1):.4f}")
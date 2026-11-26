"""Delta and vega of the arithmetic Asian call by bump-and-reprice (shared random numbers).

Hull inputs: S = 42, K = 40, T = 0.5, r = 0.10, sigma = 0.20, q = 0.
50 averaging dates, 50,000 paths per price, 20 repeats; h = 0.1 for delta, 0.005 for vega.
"""
from optlib.black_scholes import bs_delta, bs_vega
from optlib.exotics import mc_asian
from optlib.monte_carlo import mc_bump_greek

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20
n_steps, n_paths = 50, 50_000


def price_in_s(s, rng):
    return mc_asian(s, K, T, r, sigma, n_steps=n_steps, n_paths=n_paths, rng=rng)[0]


def price_in_sigma(sig, rng):
    return mc_asian(S, K, T, r, sig, n_steps=n_steps, n_paths=n_paths, rng=rng)[0]


delta, delta_se = mc_bump_greek(price_in_s, S, 0.1)
vega, vega_se = mc_bump_greek(price_in_sigma, sigma, 0.005)

print(f"Asian call delta: {delta:.4f} (SE {delta_se:.4f})   European: {bs_delta(S, K, T, r, sigma):.4f}")
print(f"Asian call vega:  {vega:.3f} (SE {vega_se:.3f})   European: {bs_vega(S, K, T, r, sigma):.3f}")
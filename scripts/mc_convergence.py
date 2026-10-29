"""Plot Monte Carlo pricing error against the number of paths."""
import numpy as np
import matplotlib.pyplot as plt

from optlib.black_scholes import bs_price
from optlib.monte_carlo import mc_european

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20
exact = bs_price(S, K, T, r, sigma)

path_counts = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
n_seeds = 20

rms_errors, mean_ses = [], []
for n in path_counts:
    errors, ses = [], []
    for seed in range(n_seeds):
        price, se = mc_european(S, K, T, r, sigma,
                                n_paths=n, rng=np.random.default_rng(seed))
        errors.append(price - exact)
        ses.append(se)
    rms_errors.append(np.sqrt(np.mean(np.square(errors))))   # TODO: sqrt of the mean of the squared errors
    mean_ses.append(np.mean(ses))     # TODO: mean of ses

# Fit a straight line to log(error) vs log(N); its slope is the exponent
slope = np.polyfit(np.log(path_counts), np.log(rms_errors), 1)[0]
print(f"fitted slope: {slope:.3f}  (theory: -0.5)")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(path_counts, rms_errors, "o-", label=f"RMS error vs Black-Scholes ({n_seeds} seeds)")
ax.loglog(path_counts, mean_ses, "s--", label="Average reported standard error")
reference = rms_errors[0] * np.sqrt(path_counts[0] / np.array(path_counts))
ax.loglog(path_counts, reference, ":", label="1/√N reference")
ax.set_xlabel("Number of paths N")
ax.set_ylabel("Pricing error")
ax.set_title("Monte Carlo convergence: European call (Hull example)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/mc_convergence.png", dpi=150)
print("saved figures/mc_convergence.png")
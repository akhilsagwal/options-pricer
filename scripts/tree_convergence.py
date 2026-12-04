"""Binomial tree error against Black-Scholes as the number of steps grows (Hull call)."""
import numpy as np
import matplotlib.pyplot as plt

from optlib.black_scholes import bs_price
from optlib.trees import crr_price

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20
exact = bs_price(S, K, T, r, sigma)

# 1) Doubling the steps: error and fitted log-log slope
steps = [10, 20, 40, 80, 160, 320, 640]
errors = [crr_price(S, K, T, r, sigma, n_steps=n) - exact for n in steps]
for n, e in zip(steps, errors):
    print(f"{n:>4} steps: tree {exact + e:.5f} | error {e:+.5f} | error*n {e * n:+.3f}")
slope = np.polyfit(np.log(steps), np.log(np.abs(errors)), 1)[0]
print(f"fitted slope of log|error| vs log(n): {slope:.2f}  (theory: about -1)")

# 2) Every n from 1 to 200, to show the odd-even zigzag
ns = np.arange(1, 201)
errs = [crr_price(S, K, T, r, sigma, n_steps=int(n)) - exact for n in ns]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ns, errs, ".-", linewidth=0.6)
ax.axhline(0, color="grey", linewidth=0.8)
ax.set_xlabel("Number of steps n")
ax.set_ylabel("Tree price minus Black-Scholes")
ax.set_title("CRR binomial tree convergence (Hull call)")
fig.tight_layout()
fig.savefig("figures/tree_convergence.png", dpi=150)
print("saved figures/tree_convergence.png")
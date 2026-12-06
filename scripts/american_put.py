"""Early-exercise premium and exercise boundary of the American put (CRR tree).

Hull inputs: K = 40, T = 0.5, r = 0.10, sigma = 0.20, q = 0.
1,000 steps for the table, 500 for the boundary scan.
"""
import numpy as np
import matplotlib.pyplot as plt

from optlib.black_scholes import bs_price
from optlib.trees import crr_price

K, T, r, sigma = 40.0, 0.5, 0.10, 0.20


def american_put(s, n_steps):
    return crr_price(s, K, T, r, sigma, option_type="put", n_steps=n_steps, american=True)


# 1) Table: European vs American at a range of stock prices
print(" S   European  American  premium  exercise value")
for s in [30, 32, 34, 35, 36, 38, 40, 42, 45, 50]:
    euro = bs_price(s, K, T, r, sigma, option_type="put")
    amer = american_put(s, 1000)
    print(f"{s:>3}  {euro:8.4f}  {amer:8.4f}  {amer - euro:7.4f}  {max(K - s, 0):8.2f}")

# 2) Critical price: the highest S where the American put equals K - S
grid = np.arange(30.0, 40.0, 0.01)
exercised = [s for s in grid if abs(american_put(s, 500) - (K - s)) < 1e-9]
print(f"critical price S* today: about {max(exercised):.2f}")

# 3) Plot the three curves
S = np.linspace(25, 55, 121)
euro = [bs_price(s, K, T, r, sigma, option_type="put") for s in S]
amer = [american_put(s, 500) for s in S]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(S, amer, label="American put (tree, 500 steps)")
ax.plot(S, euro, "--", label="European put (Black-Scholes)")
ax.plot(S, np.maximum(K - S, 0), ":", label="Exercise value K - S")
ax.axvline(max(exercised), color="grey", linewidth=0.8, label=f"S* ≈ {max(exercised):.2f}")
ax.set_xlabel("Stock price S")
ax.set_ylabel("Put value")
ax.set_title("American vs European put (K = 40, T = 0.5, r = 10%, σ = 20%)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/american_put.png", dpi=150)
print("saved figures/american_put.png")
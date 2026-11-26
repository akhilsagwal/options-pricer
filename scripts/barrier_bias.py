"""Measure the discretization bias of the down-and-out call against n_steps.

S = 42, K = 40, H = 38, T = 0.5, r = 0.10, sigma = 0.20, q = 0 (Hull inputs).
1,000,000 paths per row, simulated in 100 batches of 10,000 to limit memory.
Seeds: batch i uses default_rng(1000 + i) in every row.
"""
import numpy as np

from optlib.exotics import bs_down_out_call, mc_down_out_call

S, K, H, T, r, sigma = 42.0, 40.0, 38.0, 0.5, 0.10, 0.20
batch, n_batches = 10_000, 100
exact = bs_down_out_call(S, K, H, T, r, sigma)
print(f"Continuous-monitoring closed form: {exact:.4f}")

steps_list = [4, 10, 40, 160, 640]
biases = []
for n_steps in steps_list:
    results = [mc_down_out_call(S, K, H, T, r, sigma, n_steps=n_steps, n_paths=batch,
                                rng=np.random.default_rng(1000 + i))
               for i in range(n_batches)]
    prices = np.array([p for p, _ in results])
    ses = np.array([s for _, s in results])
    price = prices.mean()
    se = np.sqrt(np.sum(ses**2)) / n_batches
    bias = price - exact
    biases.append(bias)
    dt = T / n_steps
    shifted = bs_down_out_call(S, K, H * np.exp(-0.5826 * sigma * np.sqrt(dt)), T, r, sigma)
    print(f"{n_steps:>4} steps: MC {price:.4f} (SE {se:.4f}) | bias {bias:+.4f} | "
          f"bias*sqrt(n) {bias * np.sqrt(n_steps):.3f} | shifted-barrier formula {shifted:.4f}")

slope = np.polyfit(np.log(steps_list), np.log(biases), 1)[0]
print(f"fitted slope of log(bias) vs log(n_steps): {slope:.3f}  (theory: -0.5)")
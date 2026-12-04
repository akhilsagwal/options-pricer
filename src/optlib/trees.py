"""Cox-Ross-Rubinstein binomial tree for European (and, in Part 3, American) options."""
import numpy as np

from optlib.black_scholes import _validate
from optlib.monte_carlo import _payoff


def crr_price(S, K, T, r, sigma, q=0.0, option_type="call", *, n_steps, american=False):
    """
    Price an option on a Cox-Ross-Rubinstein binomial tree with n_steps steps.

    american=True allows early exercise (added in Part 3).
    """
    # 1. _validate(...); n_steps >= 1, else ValueError
    _validate(S, K, T, sigma, option_type)
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    # 2. dt = T / n_steps; u = exp(sigma * sqrt(dt)); d = 1 / u
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    #    disc = exp(-r * dt); p = (exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)
    #    if not 0 < p < 1: raise ValueError (steps too coarse for these inputs)
    if not 0 < p < 1:
        raise ValueError("Steps too coarse for these inputs")
    # 3. expiry layer: j, prices, V (as above)
    j = np.arange(n_steps + 1)
    prices = S * u**j * d**(n_steps - j)
    V = _payoff(prices, K, option_type)
    # 4. step back n_steps times: V = disc * (p * V[1:] + (1 - p) * V[:-1])
    for i in range(n_steps - 1, -1, -1): 
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        # #    if american: V = np.maximum(V, _payoff(prices, K, option_type))
        if american:
            j = np.arange(i + 1)
            prices = S * u**j * d**(i - j)
            V = np.maximum(V, _payoff(prices, K, option_type))
    #    (leave a comment where the American check will go in Part 3)
    # 5. return V[0]
    return V[0]
    
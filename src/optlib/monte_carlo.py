"""Monte Carlo pricing of European options under geometric Brownian motion."""
import numpy as np

from optlib.black_scholes import _validate


def simulate_terminal(S, T, r, sigma, q, n_paths, rng):
    """Draw n_paths final stock prices S_T using exact GBM simulation."""
    # Z = n_paths standard normals from rng
    # S_T = S * exp((r - q - 0.5*sigma^2)*T + sigma*sqrt(T)*Z)
    Z = rng.standard_normal(n_paths)
    S_T = S * np.exp((r - q - 0.5 * sigma**2)*T + sigma * Z * np.sqrt(T))
    return S_T

def mc_european(S, K, T, r, sigma, q=0.0, option_type="call", *, n_paths, rng):
    """
    Price a European option by Monte Carlo.

    Returns (price, standard_error).
    """
    # 1. _validate(S, K, T, sigma, option_type)
    #    and raise ValueError if n_paths < 2 (the SE needs at least 2 samples)
    # 2. S_T = simulate_terminal(...)
    # 3. payoff: call np.maximum(S_T - K, 0), put np.maximum(K - S_T, 0)
    # 4. discounted payoffs, then return (mean, std(ddof=1) / sqrt(n_paths))
    _validate(S, K, T, sigma, option_type)
    
    if n_paths <2:
        raise ValueError("SE needs at least 2 samples")
    
    S_T = simulate_terminal(S, T, r, sigma, q, n_paths, rng)

    if option_type == "call":
        payoff = np.maximum((S_T - K), 0)
    else:
        payoff = np.maximum((K - S_T), 0)
    
    disc_payoff = payoff * np.exp(-r*T)
    
    price = np.mean(disc_payoff)
    se = disc_payoff.std(ddof=1)/np.sqrt(n_paths)

    return (price,se)
"""Monte Carlo pricing of path-dependent (exotic) options under GBM."""
import numpy as np

from optlib.black_scholes import _validate, bs_price
from optlib.monte_carlo import _payoff

from scipy.stats import norm


def simulate_paths(S, T, r, sigma, q, n_steps, n_paths, rng):
    """
    Simulate GBM price paths exactly at n_steps equally spaced dates.

    Returns an array of shape (n_paths, n_steps): prices at t = T/n, 2T/n, ..., T.
    Today's price is not included.
    """
    # dt = T / n_steps
    dt = T / n_steps
    # Z = matrix of standard normals, shape (n_paths, n_steps)
    Z = rng.standard_normal((n_paths, n_steps))
    # log_steps = (r - q - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z
    log_steps = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    # return S * exp(cumulative sum of log_steps along each row)
    return S * np.exp(np.cumsum(log_steps, axis=1))



def mc_asian(S, K, T, r, sigma, q=0.0, option_type="call", *,
             n_steps, n_paths, rng, control_variate=False):
    """
    Price an arithmetic-average Asian option by Monte Carlo.

    The average uses the n_steps dates after today, ending at expiry.
    With control_variate=True, the European option of the same type and strike
    (priced exactly by Black-Scholes) is used as the control.

    Returns (price, standard_error).
    """
    # 1. _validate(...); n_steps >= 1 and n_paths >= 2, else ValueError
    _validate(S, K, T, sigma, option_type)
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2")
    # 2. paths = simulate_paths(...)
    paths = simulate_paths(S, T, r, sigma, q, n_steps, n_paths, rng)
    # 3. average = mean of each row
    average = np.mean(paths, axis=1)    
    # 4. Y = discount * _payoff(average, K, option_type)
    discount = np.exp(-r * T)
    Y = discount * _payoff(average, K, option_type) 
    # 5. if not control_variate: return Y's mean and SE
    if not control_variate:
        return np.mean(Y), Y.std(ddof=1) / np.sqrt(n_paths)
    X = discount * _payoff(paths[:, -1], K, option_type)
    known = bs_price(S, K, T, r, sigma, q, option_type)
    b = np.cov(Y, X)[0, 1] / np.var(X, ddof=1)
    adjusted = Y - b * (X - known)
    return np.mean(adjusted), adjusted.std(ddof=1) / np.sqrt(n_paths)
    # 6. control: X = discount * _payoff(final prices, K, option_type)
    #             known = bs_price(S, K, T, r, sigma, q, option_type)
    #             b, adjusted values, mean and SE, exactly as in mc_european
    

def bs_down_out_call(S, K, H, T, r, sigma, q=0.0):
    """Continuously monitored down-and-out call (valid for H <= K and H < S)."""
    # _validate(S, K, T, sigma)
    _validate(S, K, T, sigma)
    # ValueError unless 0 < H < S and H <= K
    if not (0 < H < S and H <= K):
        raise ValueError("barrier must be 0 < H < S and H <= K")
    # lam = (r - q + 0.5 * sigma**2) / sigma**2
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    # y = np.log(H**2 / (S * K)) / (sigma * np.sqrt(T)) + lam * sigma * np.sqrt(T)
    y = np.log(H**2 / (S * K)) / (sigma * np.sqrt(T)) + lam * sigma * np.sqrt(T)
    # c_in = S*exp(-qT)*(H/S)**(2*lam)*N(y) - K*exp(-rT)*(H/S)**(2*lam - 2)*N(y - sigma*sqrt(T))
    c_in = (S * np.exp(-q * T) * (H / S)**(2 * lam) * norm.cdf(y) -
            K * np.exp(-r * T) * (H / S)**(2 *lam - 2) * norm.cdf(y - sigma * np.sqrt(T)))    
    
    # return bs_price(S, K, T, r, sigma, q, "call") - c_in 
    return bs_price(S, K, T, r, sigma, q, "call") - c_in 
    ...


def mc_down_out_call(S, K, H, T, r, sigma, q=0.0, *, n_steps, n_paths, rng):
    """
    Down-and-out call by Monte Carlo. The barrier is checked only at the
    n_steps monitoring dates, so the price is biased upward (see tests).
    Returns (price, standard_error).
    """
    # same input checks as above, plus n_steps >= 1 and n_paths >= 2
    _validate(S, K, T, sigma)
    if not (0 < H < S and H <= K):
        raise ValueError("barrier must be 0 < H < S and H <= K")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2")
    
    # paths = simulate_paths(...)
    paths = simulate_paths(S, T, r, sigma, q, n_steps, n_paths, rng)
    # alive = paths.min(axis=1) > H      # True if the path never touched H
    alive = paths.min(axis=1) > H    
    # Y = discount * alive * np.maximum(paths[:, -1] - K, 0)
    discount = np.exp(-r * T)
    Y = discount * alive * np.maximum(paths[:, -1] - K, 0)

    # return Y.mean(), Y.std(ddof=1) / np.sqrt(n_paths)
    return Y.mean(), Y.std(ddof=1) / np.sqrt(n_paths)
    ...
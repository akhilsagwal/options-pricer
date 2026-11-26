"""Monte Carlo pricing of European options under geometric Brownian motion."""
import numpy as np

from optlib.black_scholes import _validate

def terminal_from_normals(S, T, r, sigma, q, Z):
    """Turn given standard normals Z into final stock prices S_T (exact GBM)."""
    # move your S_T formula line here, then return S_T
    S_T = S * np.exp((r - q - 0.5 * sigma**2)*T + sigma * Z * np.sqrt(T))
    return S_T


def simulate_terminal(S, T, r, sigma, q, n_paths, rng):
    """Draw n_paths final stock prices S_T using exact GBM simulation."""
    Z = rng.standard_normal(n_paths)
    return terminal_from_normals(S, T, r, sigma, q, Z)

def _payoff(S_T, K, option_type):
    """Undiscounted European payoff for each final price."""
    # call: np.maximum(S_T - K, 0); put: np.maximum(K - S_T, 0)
    if option_type == "call":
        return np.maximum(S_T - K,0)
    elif option_type == "put":
        return np.maximum(K - S_T,0)
    else:
        raise ValueError("option_type needs to be either put or a call")

def mc_european(S, K, T, r, sigma, q=0.0, option_type="call", *, n_paths, rng, antithetic=False, control_variate=False):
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
    
    if antithetic and control_variate:
        raise ValueError("choose either antithetic or control_variate, not both")

    if control_variate:
        # 1. S_T = simulate_terminal(...)
        S_T = simulate_terminal(S, T, r, sigma, q, n_paths, rng)
        # 2. Y = discounted payoffs          (discount * _payoff(...))
        if option_type == "call":
            Y = _payoff(S_T,K,option_type) * np.exp(-r*T)
        else:
            Y = _payoff(S_T,K,option_type) * np.exp(-r*T)   
        # 3. X = discounted stock prices     (discount * S_T)
        X = S_T * np.exp(-r*T)
        # 4. known = S * exp(-q * T)         exact average of X
        known = S * np.exp(-q * T)
        # 5. b = Cov(Y, X) / Var(X)
        b = np.cov(Y, X)[0, 1] / np.var(X, ddof=1)
        # 6. adjusted = Y - b * (X - known)
        adjusted = Y - b * (X - known)
        # 7. return adjusted.mean(), adjusted.std(ddof=1) / sqrt(n_paths)
        return adjusted.mean(), adjusted.std(ddof=1) / np.sqrt(n_paths)

    
    if not antithetic:
    
        S_T = simulate_terminal(S, T, r, sigma, q, n_paths, rng)

        if option_type == "call":
            payoff = _payoff(S_T,K,option_type)
        else:
            payoff = _payoff(S_T,K,option_type)
        
        disc_payoff = payoff * np.exp(-r*T)
        
        price = np.mean(disc_payoff)
        se = disc_payoff.std(ddof=1)/np.sqrt(n_paths)

        return (price,se)
    
    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError("n_paths must be even")

        n_pairs = n_paths // 2

        Z = rng.standard_normal(n_pairs)

        S_up = terminal_from_normals(S,T,r,sigma,q,Z)

        S_down = terminal_from_normals(S,T,r,sigma,q,-Z)

        pair_avg_disc = 0.5 * (_payoff(S_up,K,option_type) + _payoff(S_down,K,option_type)) * np.exp(-r * T)

        price = np.mean(pair_avg_disc)
        se = pair_avg_disc.std(ddof=1)/np.sqrt(n_pairs)

        return (price,se)


def mc_bump_greek(price_fn, x, h, *, n_repeats=20, seed=0):
    """
    Central-difference Greek of a Monte Carlo price, using shared random numbers.

    price_fn(value, rng) must return the price when the bumped input equals `value`.
    In each repeat the up run (x + h) and the down run (x - h) use the SAME seed;
    different repeats use different seeds.

    Returns (greek, standard_error): the mean of the repeats, and their spread
    divided by sqrt(n_repeats).
    """
    # 1. n_repeats must be at least 2, else ValueError
    if n_repeats < 2:
        raise ValueError("n_repeats must be at least 2")
    # 2. for each repeat i:
    for i in range(n_repeats):
        #    up = price_fn(x + h, np.random.default_rng(seed + i))
        #    down = price_fn(x - h, np.random.default_rng(seed + i))
        #    estimate_i = (up - down) / (2 * h)
        up = price_fn(x + h, np.random.default_rng(seed + i))
        down = price_fn(x - h, np.random.default_rng(seed + i))
        estimate_i = (up - down) / (2 * h)
        if i == 0:
            estimates = [estimate_i]
        else:
            estimates.append(estimate_i)
    # 3. return the mean of the estimates and std(ddof=1) / sqrt(n_repeats)
    return np.mean(estimates), np.std(estimates, ddof=1) / np.sqrt(n_repeats)

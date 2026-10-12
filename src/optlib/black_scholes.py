"""Black-Scholes prices for European calls and puts."""
import numpy as np
from scipy.stats import norm


def bs_price(S, K, T, r, sigma, q=0.0, option_type="call"):
    """
    Price a European option with the Black-Scholes formula.

    S           : stock price today (> 0)
    K           : strike (> 0)
    T           : time to expiry in years (> 0)
    r           : interest rate, e.g. 0.10 for 10%
    sigma       : volatility, e.g. 0.20 for 20% (> 0)
    q           : dividend yield (default 0)
    option_type : "call" or "put"
    """
    # --- Check the inputs ---------------------------------------------
    # If option_type is not "call" or "put", raise ValueError.
    if option_type not in ("call","put"):
        raise ValueError("option_type must be 'call' or 'put'")
    # If S, K, T or sigma is <= 0, raise ValueError.
    if np.any(np.asarray(S) <= 0):
        raise ValueError("S must be positive")
    if np.any(np.asarray(K) <= 0):
        raise ValueError("K must be positive")
    if np.any(np.asarray(T) <= 0):
        raise ValueError("T must be positive")
    if np.any(np.asarray(sigma) <= 0):
        raise ValueError("sigma must be positive")

    # --- Step 1 and 2: d1 and d2 ----------------------------------------
    vol_sqrt_t = sigma * np.sqrt(T)

    # d1 = [ln(S/K) + (r - q + 0.5*sigma^2) * T] / vol_sqrt_t
    d1 = (np.log(S/K) + (r - q + 0.5*sigma**2)*T) / (vol_sqrt_t)
    
    # d2 = d1 - vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    

    # --- Step 3 and 4: price --------------------------------------------
    # call: S * e^(-qT) * N(d1)  -  K * e^(-rT) * N(d2)
    call = (S * np.exp((-q)*T) * norm.cdf(d1))  -  (K * np.exp((-r)*T) * norm.cdf(d2))
    # put:  K * e^(-rT) * N(-d2) -  S * e^(-qT) * N(-d1)
    put = (K * np.exp((-r)*T) * norm.cdf(-d2)) - (S * np.exp((-q)*T) * norm.cdf(-d1))
    
    if option_type == "call":
        return call
    return put
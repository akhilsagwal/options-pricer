"""Black-Scholes prices for European calls and puts."""
import numpy as np
from scipy.stats import norm

def _validate(S, K, T, sigma, option_type="call"):
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if np.any(np.asarray(S) <= 0):
        raise ValueError("S must be positive")
    if np.any(np.asarray(K) <= 0):
        raise ValueError("K must be positive")
    if np.any(np.asarray(T) <= 0):
        raise ValueError("T must be positive")
    if np.any(np.asarray(sigma) <= 0):
        raise ValueError("sigma must be positive")


def _d1_d2(S, K, T, r, sigma, q):
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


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
    _validate(S, K, T, sigma, option_type)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)

    # --- Step 1 and 2: d1 and d2 ----------------------------------------
    vol_sqrt_t = sigma * np.sqrt(T)

    # d1 = [ln(S/K) + (r - q + 0.5*sigma^2) * T] / vol_sqrt_t
    # d2 = d1 - vol_sqrt_t
   
    

    # --- Step 3 and 4: price --------------------------------------------
    # call: S * e^(-qT) * N(d1)  -  K * e^(-rT) * N(d2)
    call = (S * np.exp((-q)*T) * norm.cdf(d1))  -  (K * np.exp((-r)*T) * norm.cdf(d2))
    # put:  K * e^(-rT) * N(-d2) -  S * e^(-qT) * N(-d1)
    put = (K * np.exp((-r)*T) * norm.cdf(-d2)) - (S * np.exp((-q)*T) * norm.cdf(-d1))
    
    if option_type == "call":
        return call
    return put

def bs_delta(S, K, T, r, sigma, q=0.0, option_type="call"):
    # call:  e^(-qT) * N(d1)
    # put:  -e^(-qT) * N(-d1)
    _validate(S, K, T, sigma, option_type)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if option_type == "call":
        return np.exp((-q)*T) * norm.cdf(d1)
    
    else:
        return -np.exp((-q)*T) * norm.cdf(-d1)
    


def bs_gamma(S, K, T, r, sigma, q=0.0):
    # Same for call and put, so no option_type.
    # e^(-qT) * n(d1) / (S * sigma * sqrt(T))
    vol_sqrt_t = sigma * np.sqrt(T)
    _validate(S, K, T, sigma)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    return ( np.exp((-q)*T) * norm.pdf(d1) )/ (S * sigma * np.sqrt(T))


def bs_vega(S, K, T, r, sigma, q=0.0):
    # Same for call and put. Per 1.00 of volatility.
    # S * e^(-qT) * n(d1) * sqrt(T)
    vol_sqrt_t = sigma * np.sqrt(T)
    _validate(S, K, T, sigma)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    return S * np.exp((-q)*T) * norm.pdf(d1) * np.sqrt(T)


def bs_theta(S, K, T, r, sigma, q=0.0, option_type="call"):
    # Per year. Both start with the same volatility part:
    #   vol_part = -S * e^(-qT) * n(d1) * sigma / (2 * sqrt(T))
    # call: vol_part + q * S * e^(-qT) * N(d1)  - r * K * e^(-rT) * N(d2)
    # put:  vol_part - q * S * e^(-qT) * N(-d1) + r * K * e^(-rT) * N(-d2)
    vol_sqrt_t = sigma * np.sqrt(T)
    _validate(S, K, T, sigma, option_type)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)

    vol_part = (-S * np.exp((-q)* T) * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))

    if option_type == "call":
        return vol_part + (q * S * np.exp((-q)*T) * norm.cdf(d1)) - (r * K * np.exp((-r)*T) * norm.cdf(d2))
    
    else:
        return vol_part - (q * S * np.exp((-q)*T) * norm.cdf(-d1)) + (r * K * np.exp((-r)*T) * norm.cdf(-d2))
    


def bs_rho(S, K, T, r, sigma, q=0.0, option_type="call"):
    # Per 1.00 of rate.
    # call:  K * T * e^(-rT) * N(d2)
    # put:  -K * T * e^(-rT) * N(-d2)
    vol_sqrt_t = sigma * np.sqrt(T)
    _validate(S, K, T, sigma, option_type)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)

    if option_type == "call":
        return K * T * np.exp((-r)*T) * norm.cdf(d2)
    
    else:
        return -K * T * np.exp((-r)*T) * norm.cdf(-d2)
    
"""Implied volatility: the sigma at which Black-Scholes reproduces a given price."""
import numpy as np

from optlib.black_scholes import _validate, bs_price, bs_vega


def implied_vol(price, S, K, T, r, q=0.0, option_type="call", *,
                tol=1e-10, max_iter=100, sigma_low=1e-4, sigma_high=5.0):
    """
    Solve bs_price(sigma) = price for sigma.

    Newton steps are used when they land inside the current bracket
    [sigma_low, sigma_high]; otherwise a bisection step is taken.
    Raises ValueError if the price is outside the no-arbitrage bounds.
    """
    _validate(S, K, T, 1.0, option_type)
    stock_pv = S * np.exp(-q * T)
    strike_pv = K * np.exp(-r * T)
    if option_type == "call":
        lower = max(stock_pv - strike_pv, 0)
        upper = stock_pv
    else:
        lower = max(strike_pv - stock_pv, 0)
        upper = strike_pv
    if not lower < price < upper:
        raise ValueError("Price is outside the no-arbitrage bounds")
    price_low = bs_price(S, K, T, r, sigma_low, q, option_type)
    price_high = bs_price(S, K, T, r, sigma_high, q, option_type)
    if not price_low <= price <= price_high:
        raise ValueError("Price is outside the bracket defined by sigma_low and sigma_high")
    lo, hi = sigma_low, sigma_high
    sigma = 0.2 if lo < 0.2 < hi else 0.5 * (lo + hi)
    for _ in range(max_iter):
        diff = bs_price(S, K, T, r, sigma, q, option_type) - price
        if abs(diff) < tol:
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = bs_vega(S, K, T, r, sigma, q)
        newton = sigma - diff / vega if vega > 0 else np.nan
        sigma = newton if lo < newton < hi else 0.5 * (lo + hi)
    raise RuntimeError("did not converge")  
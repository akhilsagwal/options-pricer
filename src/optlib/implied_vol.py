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
    # 1. _validate(S, K, T, 1.0, option_type)   (1.0 is a placeholder sigma)
    _validate(S, K, T, 1.0, option_type)
    # 2. no-arbitrage bounds (strict):
    #      stock_pv = S*exp(-q*T); strike_pv = K*exp(-r*T)
    #      call: lower = max(stock_pv - strike_pv, 0), upper = stock_pv
    #      put:  lower = max(strike_pv - stock_pv, 0), upper = strike_pv
    #      if not lower < price < upper: raise ValueError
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
    # 3. bracket check: bs_price at sigma_low <= price <= bs_price at sigma_high,
    #    else raise ValueError
    price_low = bs_price(S, K, T, r, sigma_low, q, option_type)
    price_high = bs_price(S, K, T, r, sigma_high, q, option_type)
    if not price_low <= price <= price_high:
        raise ValueError("Price is outside the bracket defined by sigma_low and sigma_high")
    # 4. lo, hi = sigma_low, sigma_high; sigma = 0.2
    lo, hi = sigma_low, sigma_high
    sigma = 0.2 if lo < 0.2 < hi else 0.5 * (lo + hi)
    # 5. repeat up to max_iter times:
    #      diff = bs_price(..., sigma, ...) - price
    #      if abs(diff) < tol: return sigma
    #      if diff > 0: hi = sigma        (price too high, answer is lower)
    #      else:        lo = sigma
    #      newton = sigma - diff / bs_vega(..., sigma, ...)
    #      sigma = newton if lo < newton < hi else 0.5 * (lo + hi)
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
    # 6. raise RuntimeError("did not converge")
    raise RuntimeError("did not converge")  
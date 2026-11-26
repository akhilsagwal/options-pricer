import numpy as np
import pytest

from optlib.black_scholes import bs_delta, bs_vega
from optlib.exotics import mc_asian
from optlib.monte_carlo import mc_bump_greek, mc_european

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_bump_delta_matches_black_scholes(option_type):
    """Bump-and-reprice delta of a European option matches the analytic delta."""
    def price(s, rng):
        return mc_european(s, K, T, r, sigma, option_type=option_type,
                           n_paths=100_000, rng=rng)[0]
    delta, se = mc_bump_greek(price, S, 0.1)
    assert abs(delta - bs_delta(S, K, T, r, sigma, option_type=option_type)) < 4 * se


def test_bump_vega_matches_black_scholes():
    """Bump-and-reprice vega of a European call matches the analytic vega."""
    def price(sig, rng):
        return mc_european(S, K, T, r, sig, n_paths=100_000, rng=rng)[0]
    vega, se = mc_bump_greek(price, sigma, 0.005)
    assert abs(vega - bs_vega(S, K, T, r, sigma)) < 4 * se


def test_one_date_asian_delta_is_european_delta():
    """With a single averaging date the Asian is a European, so the deltas agree."""
    def price(s, rng):
        return mc_asian(s, K, T, r, sigma, n_steps=1, n_paths=100_000, rng=rng)[0]
    delta, se = mc_bump_greek(price, S, 0.1)
    assert abs(delta - bs_delta(S, K, T, r, sigma)) < 4 * se


def test_asian_vega_below_european_vega():
    """Averaging lowers the effective volatility, so the Asian call has less vega."""
    def price(sig, rng):
        return mc_asian(S, K, T, r, sig, n_steps=20, n_paths=50_000, rng=rng)[0]
    vega, se = mc_bump_greek(price, sigma, 0.005)
    assert vega + 4 * se < bs_vega(S, K, T, r, sigma)
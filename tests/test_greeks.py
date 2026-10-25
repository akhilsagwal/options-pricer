import numpy as np
import pytest

from optlib.black_scholes import (
    bs_price, bs_delta, bs_gamma, bs_vega, bs_theta, bs_rho,
)

# Fixed inputs; S, q and option_type vary through parametrize
K, T, r, sigma = 40.0, 0.5, 0.10, 0.20

grid = pytest.mark.parametrize("S", [35.0, 42.0, 50.0])
divs = pytest.mark.parametrize("q", [0.0, 0.03])
types = pytest.mark.parametrize("option_type", ["call", "put"])


@grid
@divs
@types
def test_delta(S, q, option_type):
    h = S * 1e-4
    up = bs_price(S + h, K, T, r, sigma, q, option_type)
    down = bs_price(S - h, K, T, r, sigma, q, option_type)
    fd = (up - down) / (2 * h)
    analytic = bs_delta(S, K, T, r, sigma, q, option_type)
    assert analytic == pytest.approx(fd, rel=1e-5, abs=1e-8)


# TODO: test_gamma  -- second difference in S; compare with bs_gamma(S, K, T, r, sigma, q)
#                      use rel=1e-4 (second differences are a little noisier)
# TODO: test_vega   -- nudge sigma by h = 1e-4; compare with bs_vega
# TODO: test_theta  -- nudge T by h = 1e-5; remember the minus sign
# TODO: test_rho    -- nudge r by h = 1e-5

@grid
@divs
@types
def test_gamma(S, q, option_type):
    h = S * 1e-4
    up = bs_price(S + h, K, T, r, sigma, q, option_type)
    down = bs_price(S - h, K, T, r, sigma, q, option_type)
    centre = bs_price(S , K, T, r, sigma, q, option_type)
    fd = (up + down - 2 * centre)/ h**2
    analytic = bs_gamma(S, K, T, r, sigma, q)
    assert analytic == pytest.approx(fd , rel=1e-4, abs=1e-8)

@grid
@divs
@types
def test_vega(S, q, option_type):
    h = sigma * 1e-4
    up = bs_price(S, K, T, r, sigma + h, q, option_type)
    down = bs_price(S, K, T, r, sigma - h, q, option_type)
    fd = (up - down) / (2 * h)
    analytic = bs_vega(S, K, T, r, sigma, q)
    assert analytic == pytest.approx(fd, rel=1e-5, abs=1e-8)

@grid
@divs
@types
def test_theta(S, q, option_type):
    h = T * 1e-5
    up = bs_price(S, K, T + h, r, sigma, q, option_type)
    down = bs_price(S, K, T - h, r, sigma, q, option_type)
    fd = -(up - down) / (2 * h)
    analytic = bs_theta(S, K, T, r, sigma, q, option_type)
    assert analytic == pytest.approx(fd, rel=1e-5, abs=1e-8)

@grid
@divs
@types
def test_rho(S, q, option_type):
    h = r * 1e-5
    up = bs_price(S, K, T, r + h, sigma, q, option_type)
    down = bs_price(S, K, T, r - h, sigma, q, option_type)
    fd = (up - down) / (2 * h)
    analytic = bs_rho(S, K, T, r, sigma, q, option_type)
    assert analytic == pytest.approx(fd, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("greek", [bs_delta, bs_gamma, bs_vega, bs_theta, bs_rho])
def test_greeks_reject_zero_sigma(greek):
    with pytest.raises(ValueError):
        greek(42, 40, 0.5, 0.10, 0.0)
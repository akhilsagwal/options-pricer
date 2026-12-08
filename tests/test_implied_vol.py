import numpy as np
import pytest

from optlib.black_scholes import bs_price
from optlib.implied_vol import implied_vol

S, T, r = 42.0, 0.5, 0.10


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("K", [30.0, 40.0, 55.0])
@pytest.mark.parametrize("sigma", [0.2, 0.6, 1.5])
def test_round_trip(sigma, K, option_type):
    """Price with a known sigma, then recover that sigma from the price."""
    price = bs_price(S, K, T, r, sigma, option_type=option_type)
    assert implied_vol(price, S, K, T, r, option_type=option_type) == pytest.approx(sigma, abs=1e-8)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_low_vega_case_reprices(option_type):
    """Where vega is nearly zero, sigma is barely identifiable; the solver must still reprice."""
    price = bs_price(S, 55.0, T, r, 0.05, option_type=option_type)
    sigma = implied_vol(price, S, 55.0, T, r, option_type=option_type)
    assert bs_price(S, 55.0, T, r, sigma, option_type=option_type) == pytest.approx(price, abs=1e-9)


def test_hull_example():
    """A call priced at 5.00 implies a volatility of about 22.65% (worked by hand)."""
    assert implied_vol(5.00, S, 40.0, T, r) == pytest.approx(0.226534, abs=1e-6)


def test_near_expiry():
    """Short-dated options have small vega; the solver must still converge."""
    price = bs_price(S, 40.0, 0.01, r, 0.3)
    assert implied_vol(price, S, 40.0, 0.01, r) == pytest.approx(0.3, abs=1e-8)


@pytest.mark.parametrize("bad_price", [3.9, 42.5])
def test_price_outside_bounds_raises(bad_price):
    """Below S - K*exp(-rT) or above S, no volatility can produce the price."""
    with pytest.raises(ValueError):
        implied_vol(bad_price, S, 40.0, T, r)


def test_call_and_put_give_same_iv():
    """A call and a put consistent with put-call parity imply the same volatility."""
    call = 5.00
    put = call - S + 40.0 * np.exp(-r * T)
    iv_call = implied_vol(call, S, 40.0, T, r)
    iv_put = implied_vol(put, S, 40.0, T, r, option_type="put")
    assert iv_call == pytest.approx(iv_put, abs=1e-9)
import numpy as np
import pytest

from optlib.black_scholes import bs_price
from optlib.trees import crr_price

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20


def test_two_step_hand_example():
    """Matches the two-step tree worked by hand."""
    assert crr_price(S, K, T, r, sigma, n_steps=2) == pytest.approx(4.80, abs=0.005)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_converges_to_black_scholes(option_type, q):
    """With many steps the tree matches Black-Scholes."""
    tree = crr_price(S, K, T, r, sigma, q, option_type, n_steps=500)
    exact = bs_price(S, K, T, r, sigma, q, option_type)
    assert tree == pytest.approx(exact, abs=0.01)


def test_put_call_parity_exact_at_any_steps():
    """The tree prices the forward exactly, so parity holds even with few steps."""
    q = 0.03
    call = crr_price(S, K, T, r, sigma, q, "call", n_steps=37)
    put = crr_price(S, K, T, r, sigma, q, "put", n_steps=37)
    assert call - put == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-10)


def test_zero_steps_raises():
    with pytest.raises(ValueError):
        crr_price(S, K, T, r, sigma, n_steps=0)


def test_bad_probability_raises():
    """Tiny volatility with a high rate makes p > 1 on a single coarse step."""
    with pytest.raises(ValueError):
        crr_price(S, K, T, 0.5, 0.001, n_steps=1)

def test_american_call_no_dividends_equals_european():
    """Without dividends, early exercise of a call never pays."""
    euro = crr_price(S, K, T, r, sigma, n_steps=200)
    amer = crr_price(S, K, T, r, sigma, n_steps=200, american=True)
    assert amer == pytest.approx(euro, abs=1e-10)


def test_american_put_worth_more_deep_in_the_money():
    """At S = 35 the European put is below its exercise value, so the American is worth more."""
    euro = crr_price(35.0, K, T, r, sigma, option_type="put", n_steps=200)
    amer = crr_price(35.0, K, T, r, sigma, option_type="put", n_steps=200, american=True)
    assert amer > euro + 0.1


def test_american_put_never_below_exercise_value():
    """An American put is always worth at least what exercising now would pay."""
    for s in np.linspace(30, 50, 21):
        amer = crr_price(s, K, T, r, sigma, option_type="put", n_steps=200, american=True)
        assert amer >= max(K - s, 0.0) - 1e-12


def test_american_call_with_dividends_worth_more():
    """With a high dividend yield, early exercise of a deep in-the-money call pays."""
    q = 0.10
    euro = crr_price(60.0, K, T, r, sigma, q, n_steps=200)
    amer = crr_price(60.0, K, T, r, sigma, q, n_steps=200, american=True)
    assert amer > euro + 1e-4


def test_american_put_settles_as_steps_grow():
    """The American put price is stable to 0.005 between 500 and 1000 steps."""
    p500 = crr_price(S, K, T, r, sigma, option_type="put", n_steps=500, american=True)
    p1000 = crr_price(S, K, T, r, sigma, option_type="put", n_steps=1000, american=True)
    assert abs(p500 - p1000) < 0.005 
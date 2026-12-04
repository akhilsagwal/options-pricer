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
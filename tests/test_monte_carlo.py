import numpy as np
import pytest

from optlib.black_scholes import bs_price
from optlib.monte_carlo import mc_european, simulate_terminal

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_mc_matches_black_scholes(option_type, q, rng):
    price, se = mc_european(S, K, T, r, sigma, q, option_type,
                            n_paths=200_000, rng=rng)
    exact = bs_price(S, K, T, r, sigma, q, option_type)
    assert abs(price - exact) < 4 * se


# TODO: test_se_halves_when_paths_quadruple
#   Run 10_000 paths with np.random.default_rng(1) and 40_000 with default_rng(2).
#   Assert se_small / se_big == pytest.approx(2.0, rel=0.05)
def test_se_halves_when_paths_quadruple():
    price_1, se_1 = mc_european(S, K, T, r, sigma,
                            n_paths=10_000, rng=np.random.default_rng(1))
    price_2, se_2 = mc_european(S, K, T, r, sigma,
                            n_paths=40_000, rng=np.random.default_rng(2))
    
    assert se_1/se_2 == pytest.approx(2.0, rel = 0.05)

# TODO: test_same_seed_same_result
#   Two runs with np.random.default_rng(7) each must return identical (price, se).
def test_same_seed_same_result():
    price_1, se_1 = mc_european(S, K, T, r, sigma,
                            n_paths=40_000, rng=np.random.default_rng(7))
    price_2, se_2 = mc_european(S, K, T, r, sigma,
                            n_paths=40_000, rng=np.random.default_rng(7))
    
    assert se_1 == se_2
    assert price_1 == price_2


# TODO: test_terminal_mean_is_forward
#   Simulate 1_000_000 S_T values (q = 0). The mean must be within 4 SE of
#   S * exp((r - q) * T). Compute the SE of the mean the same way as for prices.
def test_terminal_mean_is_forward(rng):
    n = 1_000_000
    S_T = simulate_terminal(S, T, r, sigma, 0.0, n, rng)
    forward = S * np.exp((r - 0.0) * T)      # S * e^((r - q) * T), with q = 0
    se = S_T.std(ddof = 1)/np.sqrt(n)         # same formula as the price SE, applied to S_T
    assert abs(forward - np.mean(S_T)) < 4 * se         # the mean of S_T is within 4 SE of forward

# TODO: test_too_few_paths_raises
#   n_paths=1 must raise ValueError.
def test_too_few_paths_raises(rng):
    with pytest.raises(ValueError):
        mc_european(S, K, T, r, sigma,
                            n_paths=1, rng=rng)
import numpy as np
import pytest

from optlib.black_scholes import bs_price
from optlib.exotics import mc_asian, simulate_paths, mc_down_out_call, bs_down_out_call

S, K, T, r, sigma = 42.0, 40.0, 0.5, 0.10, 0.20


def test_path_shape_and_final_mean(rng):
    """Paths have one column per date, and the final prices average to the forward."""
    paths = simulate_paths(S, T, r, sigma, 0.0, 10, 200_000, rng)
    assert paths.shape == (200_000, 10)
    final = paths[:, -1]
    se = final.std(ddof=1) / np.sqrt(len(final))
    assert abs(final.mean() - S * np.exp(r * T)) < 4 * se


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_one_date_asian_is_european(option_type, rng):
    """With a single averaging date at expiry, the Asian is a European option."""
    price, se = mc_asian(S, K, T, r, sigma, option_type=option_type,
                         n_steps=1, n_paths=200_000, rng=rng)
    exact = bs_price(S, K, T, r, sigma, option_type=option_type)
    assert abs(price - exact) < 4 * se


def test_asian_call_cheaper_than_european(rng):
    """Averaging lowers volatility, so the Asian call is worth less than the European."""
    price, se = mc_asian(S, K, T, r, sigma, n_steps=50, n_paths=100_000, rng=rng)
    assert price + 4 * se < bs_price(S, K, T, r, sigma)


def test_zero_volatility_limit():
    """With almost no volatility the path is certain, so the price is known exactly."""
    n_steps = 4
    t = np.arange(1, n_steps + 1) * T / n_steps          # dates 0.125, 0.25, 0.375, 0.5
    certain_average = np.mean(S * np.exp(r * t))         # the stock grows at r on a certain path
    expected = np.exp(-r * T) * max(certain_average - K, 0.0)

    price, _ = mc_asian(S, K, T, r, 1e-8, n_steps=n_steps, n_paths=1_000,
                        rng=np.random.default_rng(0))
    assert price == pytest.approx(expected, abs=1e-6)


def test_control_variate_agrees_and_reduces_se():
    """The European control gives the same price as plain Monte Carlo, with a smaller SE."""
    price_plain, se_plain = mc_asian(S, K, T, r, sigma, n_steps=50, n_paths=100_000,
                                     rng=np.random.default_rng(6))
    price_cv, se_cv = mc_asian(S, K, T, r, sigma, n_steps=50, n_paths=100_000,
                               rng=np.random.default_rng(7), control_variate=True)
    # Two independent estimates: their difference has SE sqrt(se1^2 + se2^2)
    assert abs(price_plain - price_cv) < 4 * np.sqrt(se_plain**2 + se_cv**2)
    assert se_cv < se_plain


def test_zero_steps_raises(rng):
    """At least one averaging date is required."""
    with pytest.raises(ValueError, match="n_steps"):
        mc_asian(S, K, T, r, sigma, n_steps=0, n_paths=1_000, rng=rng)

def test_far_barrier_equals_european(rng):
    """A barrier that is never reached leaves an ordinary European call."""
    price, se = mc_down_out_call(S, K, 1.0, T, r, sigma,
                                 n_steps=10, n_paths=200_000, rng=rng)
    assert abs(price - bs_price(S, K, T, r, sigma)) < 4 * se


def test_knock_out_cheaper_than_european(rng):
    """The knock-out feature removes value."""
    price, se = mc_down_out_call(S, K, 38.0, T, r, sigma,
                                 n_steps=50, n_paths=100_000, rng=rng)
    assert price + 4 * se < bs_price(S, K, T, r, sigma)


def test_closed_form_limits():
    """Closed form: barrier near zero gives the vanilla call; always between 0 and vanilla."""
    vanilla = bs_price(S, K, T, r, sigma)
    assert bs_down_out_call(S, K, 1e-3, T, r, sigma) == pytest.approx(vanilla, abs=1e-9)
    assert 0 < bs_down_out_call(S, K, 38.0, T, r, sigma) < vanilla


def test_discrete_monitoring_overprices(rng):
    """Checking the barrier only at 10 dates misses dips, so the price is biased above
    the continuous closed form. Four SE separates this bias from random noise."""
    exact = bs_down_out_call(S, K, 38.0, T, r, sigma)
    price, se = mc_down_out_call(S, K, 38.0, T, r, sigma,
                                 n_steps=10, n_paths=200_000, rng=rng)
    assert price - 4 * se > exact


def test_invalid_barrier_raises(rng):
    """The barrier must lie below both the stock and the strike, and be positive."""
    for bad_H in (45.0, 41.0, 0.0):      # above S; above K; not positive
        with pytest.raises(ValueError):
            mc_down_out_call(S, K, bad_H, T, r, sigma,
                             n_steps=10, n_paths=1_000, rng=rng)
        with pytest.raises(ValueError):
            bs_down_out_call(S, K, bad_H, T, r, sigma)
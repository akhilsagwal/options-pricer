import numpy as np
import pandas as pd
import pytest

from optlib.black_scholes import bs_price
from optlib.smile import smile_from_chain

S, T, r, q = 100.0, 30 / 365, 0.04, 0.012


def fake_chain(vol_of_strike, half_spread=0.01):
    """A chain priced by Black-Scholes, with a chosen volatility at each strike."""
    strikes = np.arange(80.0, 121.0, 1.0)

    def side(kind):
        mid = np.array([bs_price(S, k, T, r, vol_of_strike(k), q, kind) for k in strikes])
        return pd.DataFrame({"strike": strikes, "bid": mid - half_spread, "ask": mid + half_spread})

    return side("call"), side("put")


def test_flat_volatility_recovered():
    """If every strike is priced at 20%, every implied volatility is 20%: no smile."""
    calls, puts = fake_chain(lambda k: 0.2)
    smile, _ = smile_from_chain(calls, puts, S, T, r, q)
    assert len(smile) >= 15
    np.testing.assert_allclose(smile["iv"], 0.2, atol=1e-8)


def test_skewed_volatility_recovered():
    """A chosen skew is recovered exactly, and low strikes come out higher."""
    vol = lambda k: 0.2 + 0.5 * (1 - k / S) ** 2 - 0.3 * (k / S - 1)
    calls, puts = fake_chain(vol)
    smile, _ = smile_from_chain(calls, puts, S, T, r, q)
    np.testing.assert_allclose(smile["iv"], [vol(k) for k in smile["strike"]], atol=1e-8)
    assert smile["iv"].iloc[0] > smile["iv"].iloc[-1]


def test_missing_column_raises():
    calls, puts = fake_chain(lambda k: 0.2)
    with pytest.raises(KeyError):
        smile_from_chain(calls.drop(columns="bid"), puts, S, T, r, q)

from optlib.smile import implied_forward

Q_TRUE = 0.03


def chain_with_true_q():
    """Every option priced at 20% volatility, with a 3% dividend yield."""
    strikes = np.arange(80.0, 121.0, 1.0)

    def side(kind):
        mid = np.array([bs_price(S, k, T, r, 0.2, Q_TRUE, kind) for k in strikes])
        return pd.DataFrame({"strike": strikes, "bid": mid - 0.01, "ask": mid + 0.01})

    return side("call"), side("put")


def test_implied_forward_matches_true_forward():
    calls, puts = chain_with_true_q()
    F = implied_forward(calls, puts, S, T, r)
    assert F == pytest.approx(S * np.exp((r - Q_TRUE) * T), abs=1e-8)


def test_wrong_q_makes_a_jump():
    """Assuming q = 0 puts the forward too high: puts come out above calls at the money."""
    calls, puts = chain_with_true_q()
    smile, _ = smile_from_chain(calls, puts, S, T, r, 0.0)
    last_put = smile.loc[smile["type"] == "put", "iv"].iloc[-1]
    first_call = smile.loc[smile["type"] == "call", "iv"].iloc[0]
    assert last_put - first_call > 0.005


def test_implied_forward_removes_the_jump():
    calls, puts = chain_with_true_q()
    F = implied_forward(calls, puts, S, T, r)
    q_implied = r - np.log(F / S) / T
    smile, _ = smile_from_chain(calls, puts, S, T, r, q_implied)
    np.testing.assert_allclose(smile["iv"], 0.2, atol=1e-6)
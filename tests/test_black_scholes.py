import numpy as np
import pytest

from optlib.black_scholes import bs_price


# ---------------------------------------------------------------
# Test 1: a known answer (Hull's example)
# ---------------------------------------------------------------
def test_hull_example():
    # Inputs: S=42, K=40, T=0.5, r=0.10, sigma=0.20
    # Hull's answers, rounded to 2 decimals: call 4.76, put 0.81
    call = bs_price(42,40,0.5,0.1,0.2,0.0,option_type = "call")
    put = bs_price(42,40,0.5,0.1,0.2,0.0,option_type = "put")
    assert call == pytest.approx(4.76, abs=0.005)
    assert put  == pytest.approx(0.81, abs=0.005)


# ---------------------------------------------------------------
# Test 2: put-call parity, C - P = S*e^(-qT) - K*e^(-rT)
# ---------------------------------------------------------------
@pytest.mark.parametrize("K", [80, 100, 120])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(K, q):
    S, T, r, sigma = 100, 1.0, 0.05, 0.25
    call = bs_price(S,K,T,r,sigma,q=q,option_type = "call")
    put = bs_price(S,K,T,r,sigma,q=q,option_type = "put")
    forward_value = S*np.exp((-q)*T) - K*np.exp((-r)*T)   # right-hand side of parity
    assert call - put == pytest.approx(forward_value, abs=1e-10)


# ---------------------------------------------------------------
# Test 3: bad inputs must raise ValueError
# ---------------------------------------------------------------
def test_negative_sigma_raises():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, -0.2)

# TODO: write similar tests for:
#   sigma = 0
#   T = 0
#   S = -100
#   option_type = "straddle"

def test_zero_sigma_raises():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0)

def test_zero_T_raises():
    with pytest.raises(ValueError):
        bs_price(100, 100, 0, 0.05, 0.2)

def test_negative_S_raises():
    with pytest.raises(ValueError):
        bs_price(-100, 100, 1.0, 0.05, 0.2)

def test_optiontype_():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.2,option_type="straddle")


# ---------------------------------------------------------------
# Test 4: no-arbitrage bounds
# ---------------------------------------------------------------

@pytest.mark.parametrize("S", [50, 100, 150])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_no_arbitrage_bounds(S, q):
    K, T, r, sigma = 100, 1.0, 0.05, 0.25
    call = bs_price(S,K,T,r,sigma,q=q,option_type = "call")
    put = bs_price(S,K,T,r,sigma,q=q,option_type = "put")
    stock_pv = S * np.exp(-q * T)     # pv = present value
    strike_pv = K * np.exp(-r * T)
    # four asserts, one per row of the table
    assert call <= stock_pv
    assert call >= max(stock_pv - strike_pv , 0)
    assert put <= strike_pv
    assert put >= max(strike_pv - stock_pv , 0)


# ---------------------------------------------------------------
# Test 5: randomized parity
# ---------------------------------------------------------------

def test_put_call_parity_random(rng):
    n = 1000
    S = rng.uniform(50, 150, n)       # 1000 random stock prices
    K = rng.uniform(50, 150, n)
    T = rng.uniform(0.05, 5.0, n)
    r = rng.uniform(0.0, 0.10, n)
    sigma = rng.uniform(0.05, 1.0, n)
    q = rng.uniform(0.0, 0.05, n)
    call = bs_price(S,K,T,r,sigma,q=q,option_type = "call")
    put = bs_price(S,K,T,r,sigma,q=q,option_type = "put")
    forward_value = S*np.exp((-q)*T) - K*np.exp((-r)*T) 
    np.testing.assert_allclose(call - put, forward_value, atol=1e-9)


# ---------------------------------------------------------------
# Test 6: Limits
# ---------------------------------------------------------------

@pytest.mark.parametrize("K", [90, 110])
def test_small_sigma_limit(K):
    S, T, r, q = 100, 1.0, 0.05, 0.05
    call = bs_price(S, K, T, r, sigma=1e-8,q=q)
    expected = max(S * np.exp((-q)*T) - K * np.exp((-r)*T),0)
    assert call == pytest.approx(expected, abs=1e-6)

@pytest.mark.parametrize("K", [90, 110])
def test_small_T_limit(K):
    S, r, sigma = 100, 0.05, 0.2
    call = bs_price(S, K, T=1e-8, r=r, sigma=sigma)
    expected = max(S - K, 0)
    assert call == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------
# Test 7: Monotonicity
# ---------------------------------------------------------------

def test_call_increases_with_S():
    S = np.linspace(50, 150, 101)    # 101 evenly spaced values from 50 to 150
    prices = bs_price(S, 100, 1.0, 0.05, 0.25)
    assert np.all(np.diff(prices) > 0)

def test_call_increases_with_sigma():
    sigma = np.linspace(0.05, 1, 50)    # 101 evenly spaced values from 50 to 150
    prices = bs_price(100, 100, 1.0, 0.05, sigma)
    assert np.all(np.diff(prices) > 0)

def test_call_decreases_with_K():
    K = np.linspace(50, 150, 101)    # 101 evenly spaced values from 50 to 150
    prices = bs_price(100, K, 1.0, 0.05, 0.25)
    assert np.all(np.diff(prices) < 0)
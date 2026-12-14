# optlib: options pricing from first principles

A tested Python library that prices European, American and path-dependent options three independent ways (the Black-Scholes closed form, Monte Carlo simulation and a binomial tree) and checks each method against the others. Every number in this README was measured by a script in `scripts/`; the inputs and seeds are in each script's docstring.

## Objective

Build an options pricer that puts correctness before features: every method verified against a known answer, and the limits of each method measured rather than assumed.

## Approach

| Module | What it does | How it is verified |
| --- | --- | --- |
| `black_scholes.py` | Black-Scholes-Merton prices for calls and puts with a continuous dividend yield; analytic delta, gamma, vega, theta and rho | Textbook reference values (Hull); put-call parity on 1,000 random inputs; no-arbitrage bounds; small-σ and small-T limits; monotonicity; every Greek against central finite differences |
| `monte_carlo.py` | Exact GBM simulation of the terminal price; price with standard error; antithetic variates; control variate (the stock); bump-and-reprice Greeks with common random numbers | Agreement with Black-Scholes within 4 standard errors; standard error halving when paths quadruple; bit-for-bit reproducibility from a fixed seed; mean simulated price equal to the forward (checks the −½σ² term) |
| `exotics.py` | Exact GBM paths; arithmetic-average Asian option with a European-option control variate; down-and-out call by Monte Carlo and by the continuous-monitoring closed form | One averaging date reproduces Black-Scholes; zero-volatility limit; Asian call below the European; far barrier reproduces the vanilla call; discrete monitoring overprices with the predicted sign |
| `trees.py` | Cox-Ross-Rubinstein binomial tree, European and American, with vectorised backward induction | Two-step tree worked by hand; convergence to Black-Scholes; put-call parity exact at any step count; American call equal to European without dividends; American put never below exercise value |
| `implied_vol.py` | Implied volatility: Newton steps accepted only inside a bisection bracket that tightens after every evaluation | Round trips over strikes, volatilities and option types; prices outside no-arbitrage bounds raise; near-expiry and low-vega cases |
| `smile.py` | Implied-volatility smile from one expiry of an option chain; forward price implied from put-call parity | Synthetic chains with a known volatility per strike recovered exactly; a wrong forward reproduces the at-the-money jump seen in live data; the implied forward removes it |

Design choices: a `src/` layout so tests import the installed package; every random function takes an explicit `np.random.Generator` (no global seed); inputs validated with clear errors; Greeks in model units (vega per 1.00 of volatility, theta per year, rho per 1.00 of rate).

**176 tests** (`pytest -q`).

## Impact: measured results

Inputs unless stated: S = 42, K = 40, T = 0.5, r = 10%, σ = 20%, q = 0 (Hull's textbook example).

### Black-Scholes and Greeks

- Call 4.7594 and put 0.8086, matching Hull's 4.76 and 0.81. Put-call parity holds to 1e-9 on 1,000 random parameter sets.
- All five analytic Greeks agree with central finite differences of the price (relative tolerance 1e-5) for calls and puts, three spot prices and two dividend yields.

### Monte Carlo

- Error falls as 1/√N: fitted log-log slope −0.54 against the theoretical −0.5 (N = 10² to 10⁶, 20 seeds per N), and the reported standard error tracks the realised RMS error throughout.

![Monte Carlo convergence](figures/mc_convergence.png)

- Variance reduction at N = 100,000 (factor = plain variance ÷ reduced variance):

| Option | Antithetic | Control variate (stock) | Measured ρ, predicted 1/(1 − ρ²) |
| --- | --- | --- | --- |
| In-the-money call (K = 40) | 4.16× | 13.28× | 0.962, 13.29× |
| Out-of-the-money put (K = 40) | 1.25× | 1.77× | −0.659, 1.77× |
| Out-of-the-money call (K = 50) | 1.13× | 1.83× | 0.678, 1.85× |
| Deep in-the-money put (K = 50) | 19.34× | 10.43× | −0.951, 10.40× |

  Antithetic variates cancel the part of the payoff that is odd in the random draw, so they help most when the payoff is nearly linear (in the money). The control variate's measured gain matches 1/(1 − ρ²) within about 1% in every case.
- Common random numbers cut the run-to-run spread of a bump-and-reprice delta from 0.019 to 0.0008 (24×) at the same cost, and the resulting delta and vega match Black-Scholes within 4 standard errors.

### Exotic options

- **Asian call** (arithmetic average over 50 dates): 3.26 (SE 0.005) against 4.76 for the European. The European-option control variate cut variance 3.75×, matching 1/(1 − ρ²) with ρ = 0.857. Delta 0.805 (SE 0.0004) against the European's 0.779; vega 4.34 (SE 0.012), about half the European's 8.81.
- **Down-and-out call** (barrier H = 38): the continuous-monitoring closed form gives 4.2842. Checking the barrier only at simulation dates misses dips between them and overprices; 1,000,000 paths per row, SE about 0.005:

| Monitoring dates | 4 | 10 | 40 | 160 | 640 |
| --- | --- | --- | --- | --- | --- |
| Monte Carlo price | 4.6311 | 4.5467 | 4.4372 | 4.3673 | 4.3207 |
| Bias against continuous | +0.347 | +0.263 | +0.153 | +0.083 | +0.037 |

  The bias roughly halves each time the dates quadruple (fitted log-log slope −0.44 over 4 to 640 dates; asymptotic theory −0.5). The barrier-shift correction H·exp(−0.5826 σ√Δt) matches the simulated prices within 1.3 standard errors in all five cases.

### Binomial tree

- Converges to Black-Scholes with error roughly proportional to 1/n (fitted log-log slope −1.11 over 10 to 640 steps), within 0.001 from 160 steps, with an oscillation from where the strike falls relative to the final nodes.

![Binomial tree convergence](figures/tree_convergence.png)

- American call equals European to 1e-10 without dividends. American put: early exercise is optimal below a critical stock price of about 35.28; the early-exercise premium is 1.86 at S = 30, 1.07 at S = 35 and 0.004 at S = 50 (1,000 steps).

![American vs European put](figures/american_put.png)

### Implied volatility and the SPY skew

- A call priced at 5.00 implies 22.6534% volatility, found in 3 Newton steps.
- **SPY skew** (snapshot December 14, 2026; expiry January 15, 2027; spot 703.27; r = 4.18%): implied volatility solved strike by strike from bid-ask mid prices of out-of-the-money options (49 quotes):

| Strike / spot | 0.90 | 0.95 | 1.00 | 1.05 |
| --- | --- | --- | --- | --- |
| Strike | 635 (put) | 670 (put) | 705 | 740 (call) |
| Implied volatility | 28.58% | 23.61% | 19.20% | 15.09% |

  A single Black-Scholes volatility would give a flat line. The forward (706.92) is implied from put-call parity at the strikes nearest spot rather than built from an assumed dividend yield: an earlier run with an assumed yield showed a jump of about 1.5 volatility points between puts and calls at the money, which parity says cannot exist, and the parity-implied forward removes it.

![SPY implied volatility skew](figures/vol_smile.png)

## Limitations

- **Model:** geometric Brownian motion with constant volatility and interest rate, and dividends as a continuous yield. The SPY skew shows the constant-volatility assumption failing; no local or stochastic volatility model is implemented.
- **Barrier options:** only the down-and-out call. The monitoring bias is measured and the barrier shift is checked against it, but the pricer does not apply a correction. Bump-and-reprice Greeks of the barrier are noisy because its payoff jumps when a path touches the barrier.
- **Asian control variate:** a European option caps the correlation at about 0.86 for this case; a geometric-average Asian control, which has a closed form and much higher correlation, is not implemented.
- **Vectorisation:** `bs_price` and the Greeks accept arrays; `mc_european`, the exotics and `implied_vol` price one option per call.
- **Implied volatility** is poorly identified where vega is close to zero (deep out of the money, very near expiry): the solver reprices the option within tolerance, but the volatility itself is not pinned down.
- **Market data:** the smile is a single snapshot of delayed Yahoo quotes at bid-ask mid prices, with the interest rate set by hand. The parity-implied forward (706.92) sat 1.80 above the forward built from spot with a 1.2% dividend yield (705.12), an implied yield of −1.7%: an effective number that absorbs timing differences between the spot price and the option quotes, not SPY's dividend yield.

## Repository layout

```
src/optlib/        black_scholes, monte_carlo, exotics, trees, implied_vol, smile
tests/             pytest suite (176 tests)
scripts/           one script per measured result in this README
figures/           plots referenced above
data/              option-chain snapshots used for the smile
```

## Running

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",data" for yfinance (smile script only)
pytest -q
python scripts/tree_convergence.py # any script in scripts/ reproduces its result
```

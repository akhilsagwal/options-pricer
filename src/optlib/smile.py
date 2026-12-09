"""Implied-volatility smile from one expiry of an option chain."""
import numpy as np
import pandas as pd

from optlib.implied_vol import implied_vol

def implied_forward(calls, puts, spot, T, r, *, n_strikes=5):
    """
    Forward price implied by put-call parity, C - P = exp(-rT) * (F - K),
    using the n_strikes strikes nearest to spot where both a call and a put
    have a usable two-sided quote. Returns the median of the per-strike values.
    """
    cols = ["strike", "bid", "ask"]
    both = calls[cols].merge(puts[cols], on="strike", suffixes=("_c", "_p"))
    usable = (
        (both["bid_c"] > 0) & (both["ask_c"] > both["bid_c"])
        & (both["bid_p"] > 0) & (both["ask_p"] > both["bid_p"])
    )
    both = both.loc[usable]
    if len(both) == 0:
        raise ValueError("no strike has usable call and put quotes")
    nearest = both.iloc[(both["strike"] - spot).abs().argsort()[:n_strikes]]
    call_mid = 0.5 * (nearest["bid_c"] + nearest["ask_c"])
    put_mid = 0.5 * (nearest["bid_p"] + nearest["ask_p"])
    forwards = nearest["strike"] + np.exp(r * T) * (call_mid - put_mid)
    return float(np.median(forwards))


def smile_from_chain(calls, puts, spot, T, r, q=0.0, *,
                     moneyness=(0.80, 1.15), max_rel_spread=0.25):
    """
    Implied volatility for each out-of-the-money option of one expiry.

    calls, puts: DataFrames with at least 'strike', 'bid' and 'ask' columns.
    Uses puts with strike < spot and calls with strike > spot (the liquid side),
    priced at the bid-ask mid. Drops quotes with a zero bid, a crossed market,
    a spread wider than max_rel_spread of the mid, or a strike outside the
    moneyness range. Quotes outside the no-arbitrage bounds are dropped too.

    Returns (DataFrame with type, strike, moneyness, bid, ask, mid, iv sorted by
    strike, number of quotes dropped).
    """
    needed = {"strike", "bid", "ask"}
    for name, frame in (("calls", calls), ("puts", puts)):
        missing = needed - set(frame.columns)
        if missing:
            raise KeyError(f"{name} is missing columns {sorted(missing)}; "
                           f"it has {list(frame.columns)}")

    otm = pd.concat([
        puts.loc[puts["strike"] < spot].assign(type="put"),
        calls.loc[calls["strike"] > spot].assign(type="call"),
    ], ignore_index=True)

    otm["mid"] = 0.5 * (otm["bid"] + otm["ask"])
    otm["moneyness"] = otm["strike"] / spot
    ok = (
        (otm["bid"] > 0)
        & (otm["ask"] > otm["bid"])
        & ((otm["ask"] - otm["bid"]) / otm["mid"] <= max_rel_spread)
        & otm["moneyness"].between(*moneyness)
    )
    quotes = otm.loc[ok].copy()

    ivs = []
    for row in quotes.itertuples():
        try:
            ivs.append(implied_vol(row.mid, spot, row.strike, T, r, q, row.type))
        except (ValueError, RuntimeError):
            ivs.append(np.nan)
    quotes["iv"] = ivs
    result = quotes.dropna(subset=["iv"]).sort_values("strike").reset_index(drop=True)
    dropped = len(otm) - len(result)
    columns = ["type", "strike", "moneyness", "bid", "ask", "mid", "iv"]
    extra = [c for c in ("impliedVolatility", "volume", "openInterest") if c in result.columns]
    return result[columns + extra], dropped
"""Implied-volatility smile of SPY options from one expiry about a month out.

Downloads live quotes with yfinance, solves each out-of-the-money option for
implied volatility with optlib.implied_vol, saves the snapshot to data/ and the
plot to figures/vol_smile.png.

Assumptions to set before running (state them in the README):
  R: US Treasury bill rate for about one month, as a decimal (look it up today).
  The forward price is implied from put-call parity at the strikes nearest spot,
  so no dividend yield needs to be assumed; the implied yield is printed.
"""
from datetime import datetime, timezone
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf


from optlib.smile import implied_forward, smile_from_chain

TICKER = "SPY"
R = 0.0418          # <-- set to today's 1-month T-bill rate

TARGET_DAYS = 30  # pick the first expiry at least this many days away

now = datetime.now(timezone.utc)
ticker = yf.Ticker(TICKER)

spot = float(ticker.history(period="5d")["Close"].iloc[-1])

# First listed expiry at least TARGET_DAYS away. Options stop trading at the
# 4 pm New York close, about 21:00 UTC in winter; T is measured to then.
expiry, T = None, None
for date_str in ticker.options:
    close = pd.Timestamp(date_str, tz="UTC") + pd.Timedelta(hours=21)
    days = (close - now).total_seconds() / 86400
    if days >= TARGET_DAYS:
        expiry, T = date_str, days / 365
        break
if expiry is None:
    raise SystemExit("No expiry far enough out was listed.")

chain = ticker.option_chain(expiry)
forward = implied_forward(chain.calls, chain.puts, spot, T, R)
q_implied = R - np.log(forward / spot) / T   # the dividend yield consistent with that forward
smile, dropped = smile_from_chain(chain.calls, chain.puts, spot, T, R, q_implied)

stamp = now.strftime("%Y-%m-%d")
out = smile.assign(spot=spot, T=T, r=R, forward=forward, q_implied=q_implied, expiry=expiry, snapshot_utc=now.isoformat())
csv_path = f"data/{TICKER.lower()}_smile_{stamp}.csv"
out.to_csv(csv_path, index=False)

print(f"{TICKER} spot {spot:.2f} | expiry {expiry} | T {T:.4f} years | r {R}")
print(f"implied forward {forward:.2f} | implied q {q_implied:.4f} "
      f"(forward from spot with q = 0.012 would be {spot * np.exp((R - 0.012) * T):.2f})")
print(f"{len(smile)} quotes solved, {dropped} dropped by the filters")
atm = smile.iloc[(smile["moneyness"] - 1).abs().argmin()]
print(f"nearest-to-the-money: strike {atm.strike:.0f}, IV {atm.iv:.2%}")
for m in (0.90, 0.95, 1.05):
    row = smile.iloc[(smile["moneyness"] - m).abs().argmin()]
    print(f"moneyness {m:.2f}: strike {row.strike:.0f} ({row.type}), IV {row.iv:.2%}")
print(f"saved {csv_path}")

fig, ax = plt.subplots(figsize=(7, 4.5))
for kind, marker in (("put", "o"), ("call", "s")):
    part = smile[smile["type"] == kind]
    ax.plot(part["moneyness"], part["iv"], marker, markersize=4,
            label=f"OTM {kind}s, our implied_vol")
if "impliedVolatility" in smile.columns:
    ax.plot(smile["moneyness"], smile["impliedVolatility"], ".", color="grey",
            markersize=3, alpha=0.6, label="Yahoo's impliedVolatility (comparison)")
ax.axvline(1.0, color="grey", linewidth=0.8)
ax.set_xlabel("Strike / spot")
ax.set_ylabel("Implied volatility")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title(f"{TICKER} implied volatility, expiry {expiry} (snapshot {stamp})")
ax.legend()
fig.tight_layout()
fig.savefig("figures/vol_smile.png", dpi=150)
print("saved figures/vol_smile.png")
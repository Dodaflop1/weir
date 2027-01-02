# Writing a connector

A connector plugs a venue into [a run](paper-trading.md): bars in, orders out, fills back. It is an object with the methods of `weir.run.BarSource`, of `weir.run.Broker`, or of both. Weir has no connector to a real venue yet, and no way to trade real money. This page is for whoever writes the first ones, and for trying your own on a fake.

**Connectors are provisional,** like paper trading: the contract may change in a 1.x feature release, with a changelog entry.

## A connector decides nothing

It translates and transports. What is sent, when and how large is decided by the run, by rules that are the same for every venue. So a connector may not:

- change a quantity, a price, a side, a type or how long an order is good for, or round to a lot or a tick;
- split or merge orders, send one again under another id, or use another order type because the venue lacks the one asked for;
- leave out, reorder or add up executions;
- fill in a missing bar, repeat the last price, resample, adjust for splits, or give a bar that hasn't closed;
- read or change the strategy's state;
- log a key.

It says what the venue can do in `capabilities`, and what each instrument's tick, lot and smallest order are in `instrument(name)`. The run compares that with the strategy before it starts, and refuses what the venue can't express exactly.

## The contract

- **Quantities and prices are decimal text,** in both directions. Pass them on as they are.
- **`submit` does nothing for an id the venue already has.** After a crash the run may send an order again under its id, and that must never make a second one.
- **Every call ends within 10 seconds,** also when the venue doesn't answer. When it can't be reached, raise `ConnectionError` or `TimeoutError`: the run tries again. Never answer with an empty list instead: the run would take it for the truth. Any other error stops the run with exit code 3.
- **`poll` gives what happened since the last call:** closed bars as `Bar`, and from a broker `Execution`, `OrderUpdate` (an order cancelled, refused or expired), `Charge` and `Notice`. After `connect`, and after a `reconnected` notice, give the executions again, also those you have given before: the run may have died before it wrote them down. It drops the ones it has, by `exec_id`.
- **An order's end comes last.** Tell every execution of an order before you tell that it was cancelled or expired. If the venue sends them the other way round, hold the end back until the quantity it says has filled is told. After an end the run counts on nothing more of that order.
- **`positions` and `open_orders` are the whole account's,** with what isn't the run's: it refuses to start beside anything else in its instruments. Positions are signed, and have every execution within five seconds.
- **`amend`'s `qty` is what is still to fill,** not the whole order with what has filled. If your venue wants the whole, add what it has filled. It does nothing for an order the venue hasn't accepted yet.
- **`open_orders` is what the venue really has.** An order is in it once `submit` gave back, and a change once `amend` did. The run compares every position with the stops in this list, at each step and after each change. Where they fall short for five seconds it places the stop again, and halts if that doesn't help.
- **A reduce-only order must never open a position,** also when it arrives after the position is gone or has turned. The run sends the order that closes a position and the one that opens the other side together, and leaves the old stop until then. A venue that can't promise that isn't one for Weir: say `reduce_only=False` in `capabilities`.
- **`history` gives the closed bars of the past.** A run that was down asks for the ones it missed.
- **`link` names a group** in which a fill of one order cancels the others. A venue that attaches a stop and a target to the trade can use that instead.

## Keys

Name the keys the connector needs in `secrets`, such as `("token",)`. The run looks each one up in an environment variable, `WEIR_<CONNECTOR>_<NAME>`, and then in a file, `~/.config/weir/secrets.toml` or the one given as `secrets=`:

```toml
[myvenue]
token = "..."
```

The file is refused inside a git work tree or the run's directory, or if others can read it (`chmod 600`). A key is never taken from the command line or from the run's settings. `connect` gets each as a `Secret`, which prints as `***` and can't be pickled; call `reveal()` where you sign a request, and don't keep the result. Weir takes the values out of log records, error messages and the run's record, but that is a safety net: don't rely on it.

## Check it

`weir.run.testing.conformance` runs these rules against your connector on a fake of the venue, never on the real one. `make` builds a new connector on a new fake, and says what the fake saw. `cut` and `mend` make the fake unreachable and bring it back:

```python
import pandas as pd

from weir.run import SimExchange
from weir.run.testing import Rig, conformance

times = pd.date_range("2026-01-05", periods=60, freq="1min", tz="UTC", name="t")
bars = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}, index=times).assign(instrument="A")

def make():
    venue = SimExchange(bars, bar="1min")   # your connector, on your fake venue
    return Rig(broker=venue, received=lambda: venue.received, executed=lambda: venue.executed, patience=300,
               cut=venue._on_drop, mend=venue._on_back)   # your fake's own way to lose its connection

for rule in conformance(make):
    print(rule)
```

```text
The connector has every method, and says what the venue can do
An order sent twice under one id is one order
Quantities, prices, sides and types reach the venue as they were given
Every execution is told, whole, with the venue's own words, and again after a new connection
Cancelling or changing an order that isn't there does nothing
A resting order is listed until it is cancelled
Every order's end is told when all are cancelled
The venue takes the orders the capabilities name
Bars are told once they have closed, and the history has the same ones
The account's equity is a number, and positions have their sign
A reduce-only order opens nothing, also when the position turns or is gone
A venue that can't be reached is an error, never an empty answer
```

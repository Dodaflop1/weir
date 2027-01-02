"""Paper trading (design 0034): one loop around the live engine, and a record that replays.

``Runner(strategy, bars=CsvBars(...), run_dir=...)`` feeds a file's bars, or with ``FollowBars(...)`` the bars another
program is writing, to a strategy or a portfolio one closed bar at a time, fills its orders with the backtest's own
broker (``PaperBroker``)
and writes a run directory. ``strategy.backtest`` of the bars it recorded reproduces every step bit for bit, and the
runner checks that after every session; ``replay(run_dir)`` checks it again later, on either engine.

    from weir.run import CsvBars, Runner, replay
    run = Runner(strategy, bars=CsvBars("bars.csv"), run_dir="runs/demo", bar="1min").until_end()
    run.ledger, run.equity
    replay("runs/demo", strategy)

The same call on the same directory goes on with a run that was stopped or killed. ``weir run`` and ``weir replay`` are
the same from a shell. Nothing here opens a socket or needs a key.

``Limits`` are fuses on a run, and ``halt(run_dir)`` (``weir halt``) stops one from outside. ``BarSource`` and ``Broker``
are what a connector to a venue implements, and ``SimExchange`` is a venue that exists only here and misbehaves on
request (``Faults``).

**Provisional** (design 0042): the names in ``__all__`` are public, but they, ``weir run`` and ``weir replay`` may
change in a 1.x feature release, with a changelog entry. So may the files a run writes. Everything else in this
package is private and may change in any release.
"""

from .contract import (Account, BarSource, Broker, Capabilities, Charge, Execution, InstrumentInfo, Notice, Order,
                       OrderState, OrderUpdate)
from .errors import (BrokerError, DataError, Halted, Locked, ParityError, Refused, RunError, StrategyError,
                     WriteError)
from .follow import FollowBars
from .halting import halt
from .limits import Limits, Trip
from .orders import order_id
from .paper import PaperBroker
from .replay import Comparison, Replay, compare, replay
from .runner import RunStep, Runner
from .secrets import Secret
from .sim import Faults, SimCrash, SimExchange
from .sources import Bar, CsvBars

__all__ = ["Runner", "RunStep", "CsvBars", "FollowBars", "Bar", "PaperBroker", "replay", "Replay", "compare",
           "Comparison", "order_id", "RunError", "ParityError", "DataError", "Refused", "Locked",
           "StrategyError", "WriteError", "Limits", "Trip", "halt", "Halted", "BarSource", "Broker", "Order",
           "Capabilities", "InstrumentInfo", "Execution", "OrderUpdate", "Charge", "Notice", "OrderState", "Account",
           "Secret", "BrokerError", "SimExchange", "Faults", "SimCrash"]

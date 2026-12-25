"""The thread that ends a run whose loop hangs (design 0034, §3.4).

It watches the loop's heartbeat and does nothing else. When the loop hasn't come round for ``dead_man`` it leaves the
request to halt, so that the next start finds the run halted, and ends the process: the lock is freed, and the orders
that rest at the venue hold the position. It never calls the connector.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import os
import threading
import time

from .errors import Halted


class Watchdog:
    def __init__(self, run_dir: str, limit_us: int):
        self.dir, self.limit = run_dir, limit_us / 1e6
        self.last = time.monotonic()
        self.paused = 0
        self.over = threading.Event()
        threading.Thread(target=self._watch, name="weir-watchdog", daemon=True).start()

    def beat(self) -> None:
        self.last = time.monotonic()

    def __enter__(self):
        """While the run checks a day against its backtest, which may take longer: no connector is involved."""
        self.paused += 1

    def __exit__(self, *_):
        self.beat()
        self.paused -= 1

    def stop(self) -> None:
        self.over.set()

    def _watch(self) -> None:
        while not self.over.wait(min(1.0, self.limit / 10)):
            quiet = time.monotonic() - self.last
            if not self.paused and quiet > self.limit:
                self._end(quiet)

    def _end(self, quiet) -> None:
        from .halting import ask
        why = f"dead_man: the run's loop hung for {quiet:.1f} s, and its watchdog ended it"
        try:
            ask(self.dir, False, why)
            os.write(2, f"weir: {why}\n".encode())
        finally:
            os._exit(Halted.code)

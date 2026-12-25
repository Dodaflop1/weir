"""What can stop a run (design 0034, §4.1): each error has the exit code ``weir run`` ends with.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations


class RunError(Exception):
    """A run, or a replay of one, that can't go on. ``code`` is ``weir run``'s exit code for it."""
    code = 1


class ParityError(RunError):
    """The backtest of the recorded bars differs from the run: a Weir bug, or files edited since. The message names
    the first difference, and nothing more is written to the run directory."""
    code = 2


class DataError(RunError):
    """The bars can't be used: a missing column, a bar the model refuses, a bar from before its end."""
    code = 3


class StrategyError(RunError):
    """The strategy's file can't be loaded: the message says where in it."""
    code = 4


class WriteError(RunError):
    """The run's files can't be written (a full disk, no permission). What was written before can be replayed."""
    code = 8


class Refused(RunError):
    """A run that may not start: a program this phase can't run, a directory that already holds a run, or a replay
    with another program."""
    code = 5


class Locked(RunError):
    """Another process is writing this run directory."""
    code = 6


class BrokerError(RunError):
    """The broker, or its connector, failed. What it had said before is in the record, and the same command goes on."""
    code = 3


class Halted(RunError):
    """A limit or the operator halted the run (W0947). It stays halted until it is told ``clear_halt=True``."""
    code = 7

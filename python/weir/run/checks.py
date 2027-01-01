"""What is checked before a run at a real broker starts (design 0034, §3.6): the venue must be able to express exactly
what the strategy can ask for. Nothing is rounded or replaced later.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from .. import engine_py
from .contract import Broker
from .errors import Refused

ID_LENGTH = 25  # design 0031, §3.2


def _has_its_own_exit_on_close(program) -> bool:
    """Whether the rules give ``exit_on_close=``: with sleeves the broker always has the argument, for delistings."""
    ir = program.ir
    broker = next(n for n in ir.nodes if n.op == "broker")
    if not broker.params[14]:
        return False
    if not program.sleeves:
        return True
    moc = ir.nodes[broker.args[9]]
    return moc.op != "input" or program.inputs[int(moc.params[0])][0] != program.DELIST_INPUT


def gives_stops(program) -> bool:
    """Whether the program gives its positions a stop. An account rule with a level would too: ``program_at_a_broker``
    refuses it."""
    return not hasattr(program, "long_only") and next(
        n for n in program.ir.nodes if n.op == "broker").params[9] != 0.0


def _needs(program) -> tuple:
    """``(order types, whether it has a stop, whether it has a target)``."""
    if hasattr(program, "long_only"):
        return {"market"}, False, False
    p = next(n for n in program.ir.nodes if n.op == "broker").params
    blocks = engine_py.broker_blocks(p)
    at = blocks.get(engine_py.FLAG_ENTRY_ORDERS)
    limit = p[12] != 0.0
    stop_entry = at is not None and p[at[0]] != 0.0
    stop, target = p[9] != 0.0 or program.account_rules is not None, p[10] != 0.0
    entry = "stop_limit" if limit and stop_entry else "limit" if limit else "stop" if stop_entry else "market"
    return {"market", entry} | ({"stop"} if stop else set()) | ({"limit"} if target else set()), stop, target


def program_at_a_broker(program, given) -> None:
    """Refuse a program that only a paper run can trade."""
    name = f"`{program.name}`"
    if program.splits:
        raise Refused(f"{name} rescales its position across splits, which the book of a real broker's run can't follow "
                      "yet: run it on paper")
    if hasattr(program, "long_only"):
        return
    if program.ir.scaling:  # design 0036, phase 5
        raise Refused(f"{name} adds to its position or closes it in parts (`pyramiding=`, `part()` or several `leg()` "
                      "targets), and a run at a real broker sends one entry and closes all of it: run it on paper")
    size = program.size_used  # the rules' `Orders(size=)`, or the decorator's
    if not isinstance(size.value, (int, float)):
        raise Refused(f"{name} has a size that changes from bar to bar (`Orders(size=)`), and a run at a real broker "
                      "sends one fixed quantity: size with `units(n)` or `contracts(n)` of a number, or run it on paper")
    if size.mode != 0.0:
        rule = {1.0: "notional()", 2.0: "percent_of_equity()", 3.0: "risk()"}[size.mode]
        why = ("and a run at a real broker sends one fixed quantity" if program.size_at == "decision" else
               "so an entry's quantity depends on the next open, and a real broker needs it when the order is sent")
        raise Refused(f"{name} sizes with `{rule}`, {why}: size with `units(n)` or `contracts(n)`, or run it on paper")
    lot = program.lot
    if isinstance(lot, str):
        raise Refused(f"{name} rounds its {size.value:g} units to whole lots, and reads the lot from its input `{lot}`, "
                      "while a run at a real broker sends one fixed quantity: give `lot=` a number, or run it on paper")
    if lot is not None and Fraction(repr(float(size.value))) % Fraction(repr(float(lot))) != 0:
        raise Refused(f"{name} rounds its {size.value:g} units to whole lots (`lot={lot!r}`), and a run at a real broker "
                      "sends the quantity as it is: give a size that is already whole lots, or run it on paper")
    if _has_its_own_exit_on_close(program):
        raise Refused(f"{name} exits at the close (`exit_on_close=`), and a run only sees a bar once it has closed: "
                      "run it on paper")
    if program.account_rules is not None and program.account_rules.flat_by is not None:
        raise Refused(f"{name} is flat by a time of day (`flat_by=`), which is an exit at a close, and a run only sees "
                      "a bar once it has closed: run it on paper")
    if program.account_rules is not None:
        _account_rules(program, name)
    blocks = engine_py.broker_blocks(next(n for n in program.ir.nodes if n.op == "broker").params)
    at = blocks.get(engine_py.FLAG_MANAGEMENT)
    if at is not None and next(n for n in program.ir.nodes if n.op == "broker").params[at[0]] != 0.0:
        raise Refused(f"{name} has `exits_on_fill_bar=True`: its stop acts on the bar the entry fills on, and its level "
                      "isn't known before the fill: run it on paper")


def _account_rules(program, name) -> None:
    """Refuse the account rules that change what an order does after it was sent."""
    rules, size = program.account_rules, program.size_used  # the quantity that is sent, in whole lots (checked before)
    if rules.max_contracts is not None and abs(size.value) > rules.max_contracts:
        raise Refused(f"{name} sizes with {abs(size.value):g} and its account rules hold {rules.max_contracts:g} "
                      "at most (`max_contracts=`), so the strategy cuts an entry that a real broker would fill whole: "
                      f"size with {rules.max_contracts:g}, or run it on paper")
    daily = rules.daily_loss
    level = "max_drawdown=" if rules.max_drawdown is not None else "daily_loss=" if (
        daily is not None and daily.basis == "equity") else None
    if level is not None:
        raise Refused(f"{name} has an account rule with a level (`{level}`): it acts on the bar the entry fills on, and "
                      "the level isn't known before the fill: run it on paper. `Limits(max_loss=, max_session_loss=)` "
                      "halts a run at a loss")
    if daily is not None and next(n for n in program.ir.nodes if n.op == "broker").params[0] == 1.0:
        raise Refused(f'{name} turns its position (`when_in_position="reverse"`) under a realized `daily_loss=`: whether '
                      "the other side is opened depends on what closing the first one lost, and a real broker gets both "
                      "orders at once: run it on paper")


def venue(program, broker, infos: dict, grid) -> None:
    """Refuse a venue that can't take every order the program can give, naming what it lacks."""
    if not isinstance(broker, Broker):
        raise TypeError("the only brokers are `PaperBroker` and an object with the methods of `weir.run.Broker`, not "
                        f"{type(broker).__name__}")
    caps, name = broker.capabilities, f"`{program.name}`"
    types, stop, target = _needs(program)
    lacking = sorted(types - set(caps.order_types))
    if lacking:
        raise Refused(f"{name} sends {lacking[0]} orders, and `{broker.name}` doesn't take them")
    tifs = {"day"} | ({"gtc"} if types != {"market"} else set())
    if grid is not None and _closes(grid):
        tifs.add("opg")
    lacking = sorted(tifs - set(caps.tifs))
    if lacking:
        raise Refused(f"{name} needs orders good for {lacking[0]!r}, and `{broker.name}` doesn't take them")
    if not caps.reduce_only:
        raise Refused(f"`{broker.name}` has no reduce-only orders, which a run needs for "
                      + ("a stop or a target" if stop or target else "closing what the strategy doesn't hold")
                      + ": without them an exit could open a position")
    if stop and target and not (caps.linked or caps.attached_brackets):
        raise Refused(f"{name} has a stop and a target, and `{broker.name}` can't link them: after one filled, the "
                      "other could open a position")
    if caps.max_id_len < ID_LENGTH:
        raise Refused(f"`{broker.name}` takes order ids of {caps.max_id_len} characters, and Weir's have up to "
                      f"{ID_LENGTH}")
    portfolio = hasattr(program, "long_only")
    if portfolio and not program.long_only:
        short = next((i for i, x in infos.items() if not x.shortable), None)
        if not caps.short or short is not None:
            raise Refused(f"{name} sells short, and `{broker.name}` doesn't allow it"
                          + (f" for {short}" if caps.short else ""))
    tick = dict(program.inputs)["open"].tick
    for inst, info in infos.items():
        if (None if info.tick is None else Fraction(info.tick)) != tick:
            raise Refused(f"{name} has prices " + (f"in ticks of {float(tick):g}" if tick else "without a tick")
                          + f", and `{broker.name}` trades {inst} " + (
                              f"in ticks of {info.tick}: declare `Price(tick={info.tick})`" if info.tick else
                              "without one"))
    _quantities(program, broker, infos, portfolio)


def _quantities(program, broker, infos, portfolio) -> None:
    name, fractional = f"`{program.name}`", broker.capabilities.fractional
    if portfolio:
        lots = _lots(program)
        least = program.min_notional
    for inst, info in infos.items():
        lot = Fraction(info.lot) if info.lot is not None else None if fractional else Fraction(1)
        if portfolio:
            if lot is not None and (lots is None or lots % lot != 0 or not lots):
                raise Refused(f"{name} must trade in lots that `{broker.name}` takes, multiples of {float(lot):g} for "
                              f"{inst}: give `Weights(lot={float(lot):g})`")
            if info.min_notional is not None and least < float(info.min_notional):
                raise Refused(f"`{broker.name}` takes no order of {inst} below {info.min_notional}: give {name} "
                              f"`min_notional={info.min_notional}` or more")
        elif lot is not None and Fraction(repr(program.size_used.value)) % lot != 0:
            raise Refused(f"{name} trades {program.size_used.value:g} of {inst}, and `{broker.name}` takes multiples of "
                          f"{float(lot):g}")


def _lots(program) -> Fraction | None:
    """The portfolio's lot when it is one number; None for fractional units, or lots of a series."""
    node = next(n for n in program.ir.nodes if n.op == "portfolio")
    lot = program.ir.nodes[node.args[engine_py.PORTFOLIO_ARGS.index("lot")]]
    return Fraction(repr(float(lot.params[0]))) if lot.op == "const" and lot.params[0] == lot.params[0] else None


def _closes(grid) -> bool:
    """Whether the market closes between two sessions, so that an order can be for the next one's open."""
    import time
    starts, ends, _ = grid.sessions.piece(min(max(time.gmtime().tm_year, grid.sessions.first_year),
                                              grid.sessions.last_year))
    return bool((np.asarray(starts)[1:] > np.asarray(ends)[:-1]).any())

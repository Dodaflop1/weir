"""The paper broker (design 0034, D1): it fills nothing itself. The model's expected fills are the paper account's
executions, so a paper run and the backtest can't fill differently.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

from decimal import Decimal

from .orders import number
from .sources import iso

FILL_COLUMNS = ("kind", "time", "instrument", "order_id", "exec_id", "side", "qty", "price", "commission", "amount",
                "currency", "order_type", "bid", "ask", "book", "note")  # design 0031, §3.1


def decimal_text(x: float) -> str:
    """A float's shortest exact decimal, without an exponent."""
    return format(Decimal(number(x)), "f")


class PaperBroker:
    """Fills a run's orders exactly as the backtest does: it writes down the model's own fills as executions, in
    design 0031's record. ``commission`` is given where the model has it per fill (portfolios), else left empty.

    ``book``, ``name`` and ``executions()`` are private."""

    name = book = "paper"

    def executions(self, t_us: int, fills) -> list:
        """The rows of ``fills.csv`` for one step's fills."""
        rows, count = [], {}
        for f in fills:
            k = count[f["id"]] = count.get(f["id"], 0) + 1
            cost = f["more"].get("cost")
            row = dict.fromkeys(FILL_COLUMNS, "")
            row.update(kind="fill", time=iso(t_us), instrument=f["instrument"], order_id=f["id"],
                       exec_id=f"{f['id']}#{k}", side=f["side"], qty=decimal_text(f["qty"]),
                       price=decimal_text(f["price"]), commission="" if cost is None else decimal_text(cost),
                       order_type=f["type"], book=self.book)
            rows.append([row[c] for c in FILL_COLUMNS])
        return rows

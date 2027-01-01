"""Comparing the steps of a live object that ``load_state`` restored with those of one that never stopped."""

import re

_ID = re.compile(r"((?:'id': |\bid=)(?:'[^']*'|None))")


def restarted(got, want) -> str:
    """``repr(got)``, to be compared with ``repr(want)``. A snapshot holds no times, so an order that was already
    working when it was taken has the id None (design 0031, §12): such an id is read as ``want``'s. Any other id, and
    everything else, stays as it is and must be the same."""
    a, b = (_ID.split(x if isinstance(x, str) else repr(x)) for x in (got, want))
    if len(a) == len(b):
        a = [y if i % 2 and x.endswith("None") else x for i, (x, y) in enumerate(zip(a, b))]
    return "".join(a)


def besides_ids(orders):
    """A step's orders without their ids, for a test that lists them otherwise exactly. Each must have one (None after a
    restart); which one is ``test_order_ids.py``'s and ``test_order_ids_rules.py``'s business."""
    assert all("id" in o for o in orders), orders
    return [{k: v for k, v in o.items() if k != "id"} for o in orders]

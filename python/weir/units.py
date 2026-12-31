"""Unit (dimension) algebra for Weir.

Every numeric series carries a unit built from two base dimensions, ``price``
and ``volume``, with rational exponents (so ``sqrt(price**2)`` is ``price``
again). Adding a price to a volume is a compile-time error, dividing a price by
a price gives a dimensionless ``ratio``, and price * volume is ``notional``.

Boolean series (the result of comparisons) are a separate kind, as is the
internal ``error`` kind used to stop one mistake from producing a cascade of
follow-on errors.

Timestamps (#3) are the ``time`` kind: instants, in integer microseconds since
the Unix epoch. Two instants can be subtracted (giving a ``duration``, the base
dimension ``time``) and compared, but not added or scaled. A duration is an
ordinary unit, so ``price / duration`` is a speed.

Group keys for cross-sectional operators (design 0004), such as a sector, are
the ``category`` kind: integer codes that can only be compared for equality and
passed as ``by=``. Arithmetic on them is a compile-time error (W0209). A bucket
of ``cs_bucket`` (design 0024) is a category whose labels 1 to k are ordered.

Adjusted prices (design 0020) carry four more base dimensions that users never
write: ``adj_split``, ``adj_cash``, ``adj_roll`` and ``adj_vendor``. Each
exponent is the power of a scale factor the value carries (the product of the
adjustment factors since the data started, or on a vendor's series those of
later events). A value with a non-zero adjustment exponent is not a price that
traded: it may meet only values of the same type (W0214), never the broker
(W0215).

Back-adjusted futures prices (design 0020, phase 5) are the ``point`` kind: a
price plus an offset nobody knew (a vendor's) or that depends on where the data
starts (Weir's). Like instants, two of them subtract to a price and compare,
and one shifts by a price; they are never added, scaled or divided. ``adj_diff``
and ``adj_level`` name whose offset it is.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

from fractions import Fraction

_BASE = ("price", "volume", "time")
# design 0020: the adjustment dimensions (splits, cash dividends, futures rolls, a vendor's own adjustment)
ADJ_BASE = ("adj_split", "adj_cash", "adj_roll", "adj_vendor", "adj_diff", "adj_level")

# A tick size p/q must have p and q at most 2^53 (W0210): both engines then
# convert between prices and ticks in fixed-size integers.
MAX_TICK_PART = 2**53


def tick_fits(tick: Fraction) -> bool:
    """Whether the engines support this tick size (numerator and denominator at most 2^53)."""
    return tick.numerator <= MAX_TICK_PART and tick.denominator <= MAX_TICK_PART


def decimal_fraction(value) -> Fraction:
    """Read decimal floats through their shortest decimal spelling."""
    return value if isinstance(value, Fraction) else Fraction(str(value))


def tick_text(tick: Fraction) -> str:
    try:
        decimal = str(float(tick))
        if Fraction(decimal) == tick:
            return decimal
    except (OverflowError, ValueError):
        pass
    return str(tick)


class Type:
    """The static type of a series: a unit, ``bool``, or the internal error type.

    Everything on it is private; ``Price(tick=...)`` makes one with a tick."""

    __slots__ = ("kind", "dims", "tick", "ordinal")

    def __init__(self, kind: str, dims: tuple = (), *, tick: Fraction | None = None, ordinal: int | None = None):
        if tick is not None and (kind != "num" or dims != (("price", 1),) or tick <= 0):
            raise ValueError("a positive tick is only valid on Price")
        self.kind = kind  # "num" | "bool" | "time" | "category" | "point" | "error"
        self.dims = dims  # tuple of (base, Fraction) with non-zero exponents, sorted
        self.tick = tick
        # design 0024, D4: the number of buckets of a `cs_bucket` (its labels are 1 .. ordinal), None for every other
        # type. It only decides which comparisons are allowed (W0228): two types that differ in it alone are equal,
        # so a bucket is returned as a `Category` and a sweep may vary `k`.
        self.ordinal = ordinal

    def __call__(self, *, tick) -> "Type":
        if self.adjusted:  # design 0020, W0215: an adjusted price is on no grid
            from .diagnostics import Diagnostic, WeirError, caller_loc
            raise WeirError([Diagnostic(
                "W0215", f"`{self.name}` can't have a tick: an adjusted price is not a price that traded", caller_loc(),
                "tick=", ["adjusted prices are on no grid (design 0002, D8): annotate the raw prices "
                          "`Price(tick=...)` and adjust them in the signal with `adjusted(close)`"])])
        if self != Price:
            raise TypeError("tick= is only supported by Price")
        try:
            tick = decimal_fraction(tick)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("Price tick must be a positive finite number") from exc
        return Type("num", self.dims, tick=tick)

    # --- constructors -----------------------------------------------------
    @staticmethod
    def unit(**exps) -> "Type":
        dims = tuple(sorted((k, Fraction(v)) for k, v in exps.items() if Fraction(v) != 0))
        for k, _ in dims:
            if k not in _BASE and k not in ADJ_BASE:
                raise ValueError(f"unknown base dimension {k!r}")
        return Type("num", dims)

    # --- predicates -------------------------------------------------------
    @property
    def is_num(self) -> bool:
        return self.kind == "num"

    @property
    def is_bool(self) -> bool:
        return self.kind == "bool"

    @property
    def is_time(self) -> bool:
        return self.kind == "time"

    @property
    def is_category(self) -> bool:
        return self.kind == "category"

    @property
    def is_point(self) -> bool:
        """A back-adjusted price (design 0020, §4.6): a price up to an unknown offset."""
        return self.kind == "point"

    @property
    def has_time(self) -> bool:
        """A duration, or any unit with a time dimension (e.g. price / duration)."""
        return any(b == "time" for b, _ in self.dims)

    @property
    def is_error(self) -> bool:
        return self.kind == "error"

    @property
    def is_ratio(self) -> bool:
        return self.kind == "num" and not self.dims

    @property
    def adjusted(self) -> bool:
        """Whether the value carries an adjustment exponent (design 0020): it is not a price that traded."""
        return any(b in ADJ_BASE for b, _ in self.dims)

    @property
    def vendor(self) -> bool:
        """Whether the value carries a vendor's adjustment (``AdjustedPrice`` or ``BackAdjustedPrice`` as supplied, design
        0020)."""
        return any(b in ("adj_vendor", "adj_level") for b, _ in self.dims)

    def adj(self) -> dict:
        """The adjustment exponents, ``{base: exponent}``."""
        return {b: v for b, v in self.dims if b in ADJ_BASE}

    def unadjusted(self) -> "Type":
        """The same unit without its adjustment (a back-adjusted price's is ``Price``)."""
        if self.kind == "point":
            return Price
        return Type.unit(**{b: v for b, v in self.dims if b not in ADJ_BASE}) if self.kind == "num" else self

    # --- algebra ----------------------------------------------------------
    def _exp(self) -> dict:
        return dict(self.dims)

    def __mul__(self, other: "Type") -> "Type":
        e = self._exp()
        for k, v in other.dims:
            e[k] = e.get(k, Fraction(0)) + v
        return Type.unit(**e)

    def __truediv__(self, other: "Type") -> "Type":
        e = self._exp()
        for k, v in other.dims:
            e[k] = e.get(k, Fraction(0)) - v
        return Type.unit(**e)

    def pow(self, k) -> "Type":
        k = Fraction(k).limit_denominator(1000)
        return Type.unit(**{b: v * k for b, v in self.dims})

    # --- identity ---------------------------------------------------------
    def __eq__(self, other) -> bool:
        return (isinstance(other, Type) and self.kind == other.kind and self.dims == other.dims
                and self.tick == other.tick)

    def __hash__(self) -> int:
        return hash((self.kind, self.dims, self.tick))

    def __repr__(self) -> str:
        return self.name

    @property
    def name(self) -> str:
        if self.kind == "point":
            return "back-adjusted price (as supplied)" if self.vendor else "back-adjusted price"
        if self.kind != "num":
            return self.kind
        if self.tick is not None:
            return f"price[tick={tick_text(self.tick)}]"
        named = _NAMES.get(self.dims)
        if named:
            return named
        if self.adjusted:
            return _adjusted_name(self)
        num = [_fmt(b, v) for b, v in self.dims if v > 0]
        den = [_fmt(b, -v) for b, v in self.dims if v < 0]
        if not num:
            return "1/" + "·".join(den)
        return "·".join(num) + ("/" + "·".join(den) if den else "")


def _fmt(base: str, e: Fraction) -> str:
    if e == 1:
        return base
    sup = str(e) if e.denominator != 1 else str(e.numerator)
    return f"{base}^{sup}"


def _adjusted_name(ty: Type) -> str:
    """Design 0020, §4.1: ``adjusted price``, ``adjusted price (with dividends)``, ``adjusted volume``, ``adjusted
    price (as supplied)``; otherwise the unit without its adjustment and the exponents, ``price^2[adjusted^2]``."""
    adj, base = ty.adj(), ty.unadjusted()
    if set(adj) == {"adj_vendor"}:
        k = adj["adj_vendor"]
        if (base, k) in ((Price, 1), (Volume, -1)):
            return f"adjusted {base.name} (as supplied)"
        return f"{base.name}[adjusted^{_exp_text(k)} as supplied]"
    if "adj_vendor" not in adj and len(set(adj.values())) == 1 and set(adj) - {"adj_cash"} == {"adj_split", "adj_roll"}:
        k = adj["adj_split"]
        cash = " (with dividends)" if "adj_cash" in adj else ""
        if base == Price and k == 1:
            return f"adjusted price{cash}"
        return f"{base.name}[adjusted^{_exp_text(k)}{cash}]"
    if base == Volume and adj == {"adj_split": -1}:
        return "adjusted volume"
    if base == Notional and adj == {"adj_roll": 1}:
        return "adjusted notional"
    parts = [(b, v) for b, v in ty.dims if b not in ADJ_BASE]
    extra = "·".join(_fmt(b, v) for b, v in sorted(adj.items()))
    plain = Type("num", tuple(parts)).name if parts else "ratio"
    return f"{plain}[{extra}]"


def _exp_text(k) -> str:
    return str(k.numerator) if k.denominator == 1 else str(k)


Price = Type.unit(price=1)
Volume = Type.unit(volume=1)
Notional = Type.unit(price=1, volume=1)
Ratio = Type.unit()
Bool = Type("bool")
Time = Type("time")
Duration = Type.unit(time=1)
Category = Type("category")
ERROR = Type("error")
# design 0020: data adjusted by the vendor, annotated as supplied (``close: AdjustedPrice``); the types that
# `adjusted()` derives are shown by their dimensions (``adjusted price``, ``adjusted volume``)
AdjustedPrice = Type.unit(price=1, adj_vendor=1)
AdjustedVolume = Type.unit(volume=1, adj_vendor=-1)
SPLIT_ADJ = Type.unit(adj_split=1, adj_roll=1)          # what `adjusted(close)` multiplies `price` by
CASH_ADJ = Type.unit(adj_split=1, adj_roll=1, adj_cash=1)
# design 0020, phase 5: futures prices adjusted by the rolls' price differences (Panama). As supplied by a vendor,
# annotated ``close: BackAdjustedPrice``, and what ``adjusted(close, method="difference")`` gives
BackAdjustedPrice = Type("point", (("adj_level", Fraction(1)),))
BACK_ADJUSTED = Type("point", (("adj_diff", Fraction(1)),))

_NAMES = {
    Price.dims: "price",
    Volume.dims: "volume",
    Notional.dims: "notional",
    Ratio.dims: "ratio",
    Duration.dims: "duration",
}

ANNOTATION_TYPES = {"Price": Price, "Volume": Volume, "Notional": Notional, "Ratio": Ratio, "Bool": Bool,
                    "Time": Time, "Duration": Duration, "Category": Category,
                    "AdjustedPrice": AdjustedPrice, "AdjustedVolume": AdjustedVolume,
                    "BackAdjustedPrice": BackAdjustedPrice}

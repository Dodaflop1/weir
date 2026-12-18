# Sizing a Micro NQ strategy with the full-size contract's $20 point value.
from weir import Calendar, Orders, Price, contracts, strategy
from weir.futures import MNQ, Futures

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2024-01-01", end="2024-12-31")


@strategy(size=contracts(1, point_value=20.0), capital=50_000, futures=Futures(MNQ, bar="1h", calendar=cme))
def momentum(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > open)

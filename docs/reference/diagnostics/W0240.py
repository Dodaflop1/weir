# A stop at a lagged raw futures low: after a roll it is a price of the contract no longer held.
from weir import Calendar, Orders, Price, contracts, lag, strategy
from weir.futures import NQ, Futures

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2024-01-01", end="2024-12-31")


@strategy(size=contracts(1), capital=50_000, futures=Futures(NQ, bar="1h", calendar=cme))
def pullback(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > open, stop=lag(low, 5))

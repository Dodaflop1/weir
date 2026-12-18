# A roll filled as one calendar-spread order, with no cost given for that spread.
import weir.futures as wf
from weir import Calendar, Orders, Price, contracts, strategy

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2026-01-01", end="2027-12-31")
nq = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=8, at="08:30"), bar="1h", calendar=cme)


@strategy(futures=nq, size=contracts(1), capital=100_000, roll_fill="spread")
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0)

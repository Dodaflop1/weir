# Ranking only the instruments that never delist: the universe is chosen with hindsight.
from weir import Price, Ratio, cs_rank, pct_change, signal, will_delist


@signal
def momentum(close: Price) -> Ratio:
    return cs_rank(pct_change(close, 20), among=~will_delist())

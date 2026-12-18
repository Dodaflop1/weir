# Saving a strategy that was allowed to trade on restated earnings.
from weir import Events, Orders, Price, Ratio, Time, strategy, units


@strategy(size=units(100), restated="allow")
def beat(t: Time, open: Price, high: Price, low: Price, close: Price,
         eps: Events(surprise=Ratio, bar="1D", period=True, vintage="restated")) -> Orders:
    return Orders(entry=eps.surprise > 0.05)


beat.save("beat.weir-ir")

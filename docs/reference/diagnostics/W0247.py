# A percent slippage on a portfolio, whose broker takes slippage only as an amount for now.
from weir import Costs, Price, Weights, cs_rank, pct_change, portfolio


@portfolio(costs=Costs(commission_pct=0.1, slippage_pct=0.05))
def momentum(open: Price, close: Price) -> Weights:
    return Weights(cs_rank(pct_change(close, 20), pct=True))

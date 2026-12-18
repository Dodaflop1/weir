# Subtracting two prices quoted on different tick grids.
from weir import Price, signal


@signal
def basis(future: Price(tick=0.25), spot: Price(tick=0.01)) -> Price:
    return future - spot

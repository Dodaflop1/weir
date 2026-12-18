# A fixed price level on adjusted prices: its scale depends on where the data starts.
from weir import Bool, Price, Time, adjusted, signal


@signal
def cheap(t: Time, close: Price) -> Bool:
    return adjusted(close) < 5

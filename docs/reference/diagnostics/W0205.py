# Adding a bare number to a timestamp: seconds? microseconds?
from weir import Bool, Time, signal


@signal
def later(t: Time, start: Time) -> Bool:
    return t > start + 300

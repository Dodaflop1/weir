# A fixed UTC offset as a time zone: it ignores daylight saving time.
from weir import Bool, Time, hour, signal


@signal
def morning(t: Time) -> Bool:
    return hour(t, "-05:00") < 12

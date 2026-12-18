# Finding the day's last bar by checking whether the next row's date differs.
from weir import Bool, Time, lag, local_date, signal


@signal
def last_bar(t: Time) -> Bool:
    day = local_date(t, "America/New_York")
    return lag(day, -1) != day

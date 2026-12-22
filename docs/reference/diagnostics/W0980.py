# The CME calendar from exchange_calendars 4.11.1. The first part stands in for that old version, so that the example
# gives the same warning whatever you have installed.
import sys
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from weir import Calendar

days = pd.bdate_range("2024-03-04", periods=5)


class OldCMES:
    name, tz = "CMES", "America/Chicago"
    bound_min = bound_max = staticmethod(lambda: None)
    no_break = pd.Series(pd.NaT, index=days, dtype="datetime64[ns, UTC]")
    schedule = pd.DataFrame({"open": (days - pd.Timedelta(hours=7)).tz_localize(tz),
                             "close": (days + pd.Timedelta(hours=17)).tz_localize(tz),  # should be 16:00
                             "break_start": no_break, "break_end": no_break}, index=days)


old = SimpleNamespace(__version__="4.11.1", get_calendar=lambda code, **dates: OldCMES())
with mock.patch.dict(sys.modules, exchange_calendars=old):
    Calendar.exchange("CMES")

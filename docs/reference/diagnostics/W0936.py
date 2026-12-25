# The file keeps the full trading day on 24 December 2026, but New York closed at 13:00.
import pandas as pd

import weir

new_york = weir.Calendar.session("America/New_York", "09:30", "16:00", holidays=["2026-12-25"],
                                 early_closes={"2026-12-24": "13:00"})
starts = pd.date_range("2026-12-24 09:30", "2026-12-24 16:00", freq="30min", tz="America/New_York",
                       inclusive="left")
bars = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}, index=starts)
weir.check_data(bars, bar="30min", calendar=new_york, strict=True)

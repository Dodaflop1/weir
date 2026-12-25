# The vendor's file has no bars for 28 December 2026, a normal trading day in New York.
import pandas as pd

import weir

new_york = weir.Calendar.session("America/New_York", "09:30", "16:00", holidays=["2026-12-25"],
                                 early_closes={"2026-12-24": "13:00"})
days = {"2026-12-23": "16:00", "2026-12-24": "13:00", "2026-12-29": "16:00"}
starts = [t for day, close in days.items()
          for t in pd.date_range(f"{day} 09:30", f"{day} {close}", freq="30min", tz="America/New_York",
                                 inclusive="left")]
bars = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}, index=pd.DatetimeIndex(starts))
weir.check_data(bars, bar="30min", calendar=new_york, strict=True)

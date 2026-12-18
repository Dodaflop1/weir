# A cost timetable whose opening window overlaps the regular-hours window.
from weir import by_time

spread = by_time([("09:30", "10:00", 0.05),     # the open: wide
                  ("09:45", "16:00", 0.01)],    # overlaps the first window by 15 minutes
                 0.10, tz="America/New_York")

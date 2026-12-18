# Ranking the scan's own state across instruments inside the step.
from weir import Ratio, cs_rank, scan, signal


@signal
def ranked_drift(ret: Ratio) -> Ratio:
    return scan(0.0, lambda acc: 0.9 * cs_rank(acc + ret))

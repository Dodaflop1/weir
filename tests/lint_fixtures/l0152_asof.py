"""L0152: joins to a later row. Read by tests/test_lint.py, never run."""
import pandas as pd
from pandas import merge_asof

a, b = pd.read_csv("a.csv"), pd.read_csv("b.csv")

m = pd.merge_asof(a, b, on="t", direction="forward")  # expect: L0152 note
m = pd.merge_asof(a, b, on="t", direction="nearest")  # expect: L0152 note
m = merge_asof(a, b, on="t", by="ticker", direction="forward")  # expect: L0152 note

m = pd.merge_asof(a, b, on="t")  # expect: none
m = pd.merge_asof(a, b, on="t", direction="backward")  # expect: none
m = pd.merge_asof(a, b, left_on="trade_time", right_on="ts", direction="nearest")  # expect: L0152 note
m = pd.merge_asof(a, b, left_index=True, right_index=True, direction="nearest")  # expect: L0152 note
m = pd.merge_asof(a, b, on=["date"], by="ticker", direction="forward")  # expect: L0152 note
m = pd.merge_asof(a, b, on="depth", direction="nearest")  # expect: none
key = "charge"
m = pd.merge_asof(a, b, on=key, direction="nearest")  # expect: none
way = "forward"
m = pd.merge_asof(a, b, on="t", direction=way)  # expect: none

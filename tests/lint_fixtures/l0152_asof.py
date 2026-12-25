"""L0152: joins to a later row. Read by tests/test_lint.py, never run."""
import pandas as pd
from pandas import merge_asof

a, b = pd.read_csv("a.csv"), pd.read_csv("b.csv")

m = pd.merge_asof(a, b, on="t", direction="forward")  # expect: L0152
m = pd.merge_asof(a, b, on="t", direction="nearest")  # expect: L0152
m = merge_asof(a, b, on="t", by="ticker", direction="forward")  # expect: L0152

m = pd.merge_asof(a, b, on="t")  # expect: none
m = pd.merge_asof(a, b, on="t", direction="backward")  # expect: none
way = "forward"
m = pd.merge_asof(a, b, on="t", direction=way)  # expect: none

"""Comments that silence a finding. Read by tests/test_lint.py, never run."""
# weir: ignore-file[L0104]
import pandas as pd

df = pd.read_csv("bars.csv")
m = df["x"].rolling(21, center=True).mean()  # expect: none
a = df["x"].shift(-1)  # weir: ignore[L0101]  # expect: none
b = df["x"].shift(-1)  # weir: ignore[L0102, L0101]  # expect: none
c = df["x"].shift(-1)  # weir: ignore[L0103]  # expect: L0101
d = (  # weir: ignore[L0101]
    df["x"].shift(-1)  # expect: none
    + 1
)
# weir: ignore[L0101]
e = df["x"].shift(-1)  # expect: L0101
f = df["x"].shift(-1)  # noqa: L0101  # expect: L0101
# weir: ignore-file[L0101]
if df["x"].shift(-1).any():  # weir: ignore[L0101]  # expect: none
    g = df["x"].shift(-1)  # expect: L0101

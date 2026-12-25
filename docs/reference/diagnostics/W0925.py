# A vendor revised one close after the data was first tracked.
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import weir

rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))
bars = pd.DataFrame({"open": close, "high": close * 1.005, "low": close * 0.995, "close": close},
                    index=pd.date_range("2022-01-03", periods=500, freq="B"))

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "bars.csv"
    bars.to_csv(path)
    weir.dataset(path, track=True, who="ab")
    bars.iloc[100, 3] *= 1.001
    bars.to_csv(path)
    weir.dataset(path)

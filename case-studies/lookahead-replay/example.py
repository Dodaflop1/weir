"""How to use replay_check.py on your own pipeline: an honest one and a leaky one."""

import numpy as np
import pandas as pd

from replay_check import check, random_cutoffs

# 1,000 prices from a random walk, standing in for your own data
rng = np.random.default_rng(0)
data = pd.DataFrame({"price": 100 + np.cumsum(rng.normal(0, 1, 1_000))})


def honest(d):  # each price against the average of the last 20
    return d.price - d.price.rolling(20).mean()


def leaky(d):  # each price against the average of the whole history
    return d.price - d.price.mean()


cutoffs = random_cutoffs(len(data), 50, seed=1)
print(check(honest, data, cutoffs).summary())
print()
print(check(leaky, data, cutoffs).summary())

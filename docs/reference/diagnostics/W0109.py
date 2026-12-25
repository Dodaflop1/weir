# The next earnings report is no fixed number of rows ahead.
from weir import Events, Price, Time, TrainingSet, lag, lead, training_set


@training_set
def surprise(t: Time, close: Price, eps: Events(actual=Price, bar="1D")):
    return TrainingSet(features={"mom_5": close / lag(close, 5) - 1},
                       labels={"next_eps": lead(eps.actual, 1) / close})

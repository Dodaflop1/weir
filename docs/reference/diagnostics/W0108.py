# A feature computed from a label: the model would be trained on the answer.
from weir import Price, TrainingSet, lag, log_return, rolling_std, training_set
from weir.labels import fwd_return


@training_set
def momentum(open: Price, close: Price):
    vol = rolling_std(log_return(close), 20)
    fwd = fwd_return(open, 5, skip=1)
    surprise = fwd / vol
    return TrainingSet(features={"mom_20": close / lag(close, 20) - 1, "surprise": surprise},
                       labels={"fwd_5": fwd})

# Labels don't exist live: save the features, `momentum.features.save(path)`.
from weir import Price, TrainingSet, lag, training_set
from weir.labels import fwd_return


@training_set
def momentum(open: Price, close: Price):
    return TrainingSet(features={"mom_5": close / lag(close, 5) - 1},
                       labels={"fwd_5": fwd_return(open, 5, skip=1)})


momentum.save("momentum.weir")

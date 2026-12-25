"""Trial weights selected separately for each validation panel."""

from dataclasses import dataclass
import math


@dataclass
class EarlyStopping:
    patience: int
    best_mse: float = math.inf
    best_epoch: int = 0
    stopped: bool = False
    weights: dict | None = None

    def observe(self, model, epoch, mse):
        if not math.isfinite(mse):
            raise FloatingPointError("Nonfinite validation MSE")
        if mse < self.best_mse:
            self.best_mse = mse
            self.best_epoch = epoch
            self.weights = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
        self.stopped = epoch - self.best_epoch >= self.patience


def fit_checkpoints(model, train_epoch, validate, selectors, epochs, patience):
    trackers = {name: EarlyStopping(patience) for name in selectors}
    for epoch in range(1, epochs + 1):
        train_epoch()
        for name, tracker in trackers.items():
            if not tracker.stopped:
                tracker.observe(model, epoch, validate(name))
        if all(tracker.stopped for tracker in trackers.values()):
            break
    return trackers, epoch

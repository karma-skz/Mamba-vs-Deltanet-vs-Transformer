import math


class ValidationEarlyStopping:
    def __init__(self, settings, state=None):
        self.enabled = settings.get("enabled", True)
        self.patience = settings.get("patience", 5)
        self.minimum_steps = settings.get("minimum_steps", 0)
        self.min_delta = settings.get("min_delta", 0.001)
        for name, value, minimum in (
            ("patience", self.patience, 1),
            ("minimum_steps", self.minimum_steps, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(
                    f"early_stopping.{name} must be an integer >= {minimum}"
                )
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("early_stopping.min_delta must be finite and nonnegative")
        state = state or {}
        self.best_loss = state.get("best_loss", math.inf)
        self.bad_checks = state.get("bad_checks", 0)
        self.last_step = state.get("last_step", -1)

    @property
    def stopped(self):
        return (
            self.enabled
            and self.last_step >= self.minimum_steps
            and self.bad_checks >= self.patience
        )

    def update(self, loss, step):
        if not math.isfinite(loss):
            raise FloatingPointError("Early stopping requires finite validation loss")
        if step < self.last_step:
            raise ValueError("Early-stopping validation steps must not move backwards")
        if step == self.last_step or not self.enabled:
            return self.stopped
        self.last_step = step
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.bad_checks = 0
        elif step >= self.minimum_steps:
            self.bad_checks += 1
        else:
            self.bad_checks = 0
        return self.stopped

    def state_dict(self):
        return {
            "best_loss": self.best_loss,
            "bad_checks": self.bad_checks,
            "last_step": self.last_step,
        }

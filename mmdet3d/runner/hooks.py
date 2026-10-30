import torch
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class NonFiniteGuardHook(Hook):
    """Stop training once the model weights are no longer finite.

    fp16 loss scaling skips steps whose gradients overflow, but it cannot pull
    back a run that diverges: once the weights hold NaN, every later step is
    skipped and the loss scale decays to 0 while the run carries on. The first
    Bench2Drive run did this at the peak of the cyclic LR (epoch 7 of 20) and
    then spent 13 epochs, plus the whole fusion stage, on NaN weights.

    Every ``interval`` iterations, and as soon as the loss has been non-finite
    for ``patience`` iterations in a row, the weights are checked; any
    non-finite parameter raises, so the job exits non-zero and the checkpoint
    of the previous epoch stays the last one written.

    Args:
        interval (int): Iterations between weight checks.
        patience (int): Consecutive non-finite losses that trigger a check.
    """

    def __init__(self, interval=50, patience=20):
        self.interval = interval
        self.patience = patience
        self.bad_losses = 0

    def after_train_iter(self, runner):
        loss = runner.outputs.get("loss")
        if loss is not None and not torch.isfinite(loss).all():
            self.bad_losses += 1
        else:
            self.bad_losses = 0

        if self.every_n_iters(runner, self.interval) or self.bad_losses >= self.patience:
            bad = [
                name
                for name, param in runner.model.named_parameters()
                if not torch.isfinite(param).all()
            ]
            if bad:
                raise RuntimeError(
                    f"non-finite weights at iter {runner.iter + 1} "
                    f"(epoch {runner.epoch + 1}): {len(bad)} tensors, e.g. {bad[:3]}; "
                    f"the loss was non-finite for the last {self.bad_losses} iterations"
                )

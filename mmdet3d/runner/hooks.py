import torch
import torch.distributed as dist
from mmcv.runner import HOOKS, Fp16OptimizerHook, Hook


@HOOKS.register_module()
class FlooredFp16OptimizerHook(Fp16OptimizerHook):
    """Fp16OptimizerHook whose dynamic loss scale never drops below a floor.

    torch 1.10's GradScaler halves the scale on every skipped step with no
    lower bound. A run of skips (e.g. NaN forwards) first degrades training:
    at small scales the fp16 backward underflows and AdamW steps on distorted
    gradients. Then, at scale <= 2**-128, inv_scale = 1/scale is inf. unscale_
    checks the *scaled* gradients, so zero gradients turn into 0 * inf = NaN
    without setting found_inf, and one step writes NaN into every weight. This
    happened in the first Bench2Drive run.

    Args:
        min_loss_scale (float): Smallest scale allowed after an update.
    """

    def __init__(self, *args, min_loss_scale=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_loss_scale = float(min_loss_scale)

    def after_train_iter(self, runner):
        super().after_train_iter(runner)
        scale = self.loss_scaler.get_scale()
        if scale < self.min_loss_scale:
            self.loss_scaler.update(self.min_loss_scale)
            runner.meta.setdefault("fp16", {})["loss_scaler"] = self.loss_scaler.state_dict()
            scale = self.min_loss_scale
        runner.log_buffer.update({"loss_scale": scale})


@HOOKS.register_module()
class NonFiniteGuardHook(Hook):
    """Stop training once the model weights are no longer finite.

    fp16 loss scaling skips steps whose gradients overflow, but it cannot pull
    back a run that diverges: once the weights hold NaN, every later step is
    skipped and the loss scale decays to 0 while the run carries on. The first
    Bench2Drive run did this at the peak of the cyclic LR (epoch 7 of 20) and
    then spent 13 epochs, plus the whole fusion stage, on NaN weights.

    Every ``interval`` iterations the weights and floating-point buffers
    (BN running statistics, which a single NaN batch poisons for evaluation and
    checkpoints) are checked. It raises on any non-finite tensor, or if the
    loss was non-finite for ``patience`` iterations in a row since the last
    check. The job then exits non-zero and the previous epoch's checkpoint
    stays the last one written. The check runs on the same iterations on every
    rank, which agree through an all-reduce.

    Args:
        interval (int): Iterations between checks.
        patience (int): Consecutive non-finite losses that abort the run.
    """

    def __init__(self, interval=50, patience=20):
        self.interval = interval
        self.patience = patience
        self.bad_losses = 0
        self.streak = False

    def after_train_iter(self, runner):
        loss = runner.outputs.get("loss")
        if loss is not None and not torch.isfinite(loss).all():
            self.bad_losses += 1
        else:
            self.bad_losses = 0
        self.streak = self.streak or self.bad_losses >= self.patience

        if not self.every_n_iters(runner, self.interval):
            return
        tensors = list(runner.model.named_parameters()) + [
            (name, buf) for name, buf in runner.model.named_buffers() if buf.is_floating_point()
        ]
        bad = [name for name, t in tensors if not torch.isfinite(t).all()]
        failed = torch.tensor(float(bool(bad) or self.streak), device=tensors[0][1].device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item() > 0:
            raise RuntimeError(
                f"training diverged at iter {runner.iter + 1} (epoch {runner.epoch + 1}): "
                f"{len(bad)} non-finite tensors on this rank, e.g. {bad[:3]}; "
                f"{'a' if self.streak else 'no'} run of {self.patience}+ non-finite losses"
            )

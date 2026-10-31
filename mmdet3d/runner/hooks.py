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

    Every ``interval`` iterations and at the end of every epoch (before the
    checkpoint and evaluation hooks when registered at ABOVE_NORMAL), on the
    same iterations on every rank:

    - non-finite weights, or a run of ``patience`` non-finite losses since the
      last check, abort the run, so the previous epoch's checkpoint stays the
      last one written;
    - non-finite floating-point buffers (BN running statistics) are repaired by
      copying all buffers from the lowest rank whose buffers are finite. One
      overflowing batch poisons them even though GradScaler skips its step;
      with ``broadcast_buffers=False`` they would stay poisoned on that rank
      and reach evaluation and checkpoints through rank 0. If no rank has
      finite buffers the run aborts.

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
        if self.every_n_iters(runner, self.interval):
            self._check(runner)

    def after_train_epoch(self, runner):
        self._check(runner)

    def _check(self, runner):
        model = runner.model
        params = list(model.named_parameters())
        buffers = [(n, b) for n, b in model.named_buffers() if b.is_floating_point()]
        bad_params = [n for n, p in params if not torch.isfinite(p).all()]
        bad_buffers = [n for n, b in buffers if not torch.isfinite(b).all()]
        device = params[0][1].device

        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        world = dist.get_world_size() if distributed else 1
        failed = torch.tensor(float(bool(bad_params) or self.streak), device=device)
        buffers_bad = torch.zeros(world, device=device)
        buffers_bad[rank] = float(bool(bad_buffers))
        if distributed:
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            dist.all_reduce(buffers_bad, op=dist.ReduceOp.MAX)

        if failed.item() > 0:
            raise RuntimeError(
                f"training diverged at iter {runner.iter + 1} (epoch {runner.epoch + 1}): "
                f"{len(bad_params)} non-finite weights on this rank, e.g. {bad_params[:3]}; "
                f"{'a' if self.streak else 'no'} run of {self.patience}+ non-finite losses"
            )
        if buffers_bad.sum().item() == 0:
            return
        clean = (buffers_bad == 0).nonzero()
        if len(clean) == 0:
            raise RuntimeError(
                f"non-finite buffers on every rank at iter {runner.iter + 1}, e.g. {bad_buffers[:3]}"
            )
        src = int(clean[0].item())
        for _, buf in buffers:
            dist.broadcast(buf, src)
        if bad_buffers:
            runner.logger.warning(
                f"iter {runner.iter + 1}: replaced {len(bad_buffers)} non-finite buffers "
                f"(e.g. {bad_buffers[:2]}) on rank {rank} with rank {src}'s"
            )

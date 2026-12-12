#!/bin/bash
# NAVSIM BEVFusion stage 1 only: LiDAR-only TransFusion on the 360-degree grid
# (x, y in [-32, 32] m, 100 x 100 BEV, 0.64 m). Same stage-1 settings as
# train_navsim_360.sh, which continues with the camera+LiDAR stage 2:
#
#   lidar/voxelnet.yaml  20 ep, 6/GPU x 4 = 24 per step
#
# The +-32 m box holds ~1.6x the non-empty voxels of the 64 m front grid, so 6/GPU
# is unmeasured; keep BS x ACC x GPUs at 24 when lowering it:
#   BS=3 ACC=2 ./train_navsim_360_lidar.sh
# Evaluation (navtest, +-32 m) every 5 epochs.
#
#   setsid nohup ./train_navsim_360_lidar.sh > runs/navsim-lidar-only-360_chain.log 2>&1 &
#   SMOKE=1 ./train_navsim_360_lidar.sh   # 1-epoch dry run
#
# Re-running resumes: a finished run (latest.pth at the final epoch) is skipped, and
# an interrupted one resumes from its latest.pth. The run dir is train_navsim_360.sh's
# stage-1 dir, so that script later skips stage 1 and starts stage 2 from it.

set -u
cd "$(dirname "$0")" || exit 9

VENV=${VENV:-/venv/bevfusion}
[[ -d "$VENV/bin" ]] && export PATH=$VENV/bin:$PATH
export NCCL_SOCKET_IFNAME=lo OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
# expandable_segments needs torch >= 2.1; pass PYTORCH_CUDA_ALLOC_CONF= on older torch.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}
NP=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

CFG=configs/navsim/det/transfusion/secfpn/lidar/voxelnet.yaml
EPOCHS=20
EVAL_INTERVAL=5
DIR=runs/navsim-lidar-only-360
BS=${BS:-6}; ACC=${ACC:-1}
EXTRA=()
if [[ "${SMOKE:-0}" == 1 ]]; then
    EPOCHS=1
    EVAL_INTERVAL=1
    DIR=runs/_setup_360/smoke_s1
    # Info-file subsets carry no grid, so the 64 m setup's ones work here.
    SMOKE_TRAIN=${SMOKE_TRAIN:-runs/_setup_64m/smoke_train_400.pkl}
    SMOKE_VAL=${SMOKE_VAL:-runs/_setup_64m/smoke_val_64.pkl}
    for f in "$SMOKE_TRAIN" "$SMOKE_VAL"; do
        [[ -e "$f" ]] || { echo "SMOKE: $f not found; set SMOKE_TRAIN / SMOKE_VAL" >&2; exit 1; }
    done
    EXTRA=(--data.train.ann_file "$SMOKE_TRAIN"
           --data.val.ann_file "$SMOKE_VAL" --log_config.interval 5)
fi
LOG=$DIR.events

log() { echo "[$(date '+%F %T %Z')] $*" | tee -a "$LOG"; }

ckpt_epoch() {
    [[ -e "$1" ]] || { echo -1; return; }
    python - "$1" <<'PY' 2>/dev/null || echo -1
import sys, torch
try:
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
except TypeError:  # torch < 1.13 has no weights_only
    ck = torch.load(sys.argv[1], map_location="cpu")
print(int(ck.get("meta", {}).get("epoch", -1)))
PY
}

STAGE_ARGS=(--data.samples_per_gpu "$BS")
(( ACC > 1 )) && STAGE_ARGS+=(--optimizer_config.cumulative_iters "$ACC")

mkdir -p "${DIR%/*}"
echo $$ > "$DIR.pid"
log "lidar start: GPUs $CUDA_VISIBLE_DEVICES (np $NP), epochs $EPOCHS, smoke=${SMOKE:-0}, ${BS}x${ACC} per GPU -> $DIR"

if [[ "$(ckpt_epoch "$DIR/latest.pth")" == "$EPOCHS" ]]; then
    log "$DIR/latest.pth is already epoch $EPOCHS, nothing to do"
    exit 0
fi
for attempt in 1 2 3; do
    start=()
    if [[ -e "$DIR/latest.pth" ]]; then
        start=(--resume_from "$DIR/latest.pth")
        log "attempt $attempt: resuming from $DIR/latest.pth"
    else
        log "attempt $attempt: fresh start"
    fi
    torchpack dist-run -np "$NP" python tools/train.py "$CFG" \
        "${start[@]}" "${STAGE_ARGS[@]}" "${EXTRA[@]}" \
        --max_epochs "$EPOCHS" \
        --checkpoint_config.max_keep_ckpts -1 \
        --evaluation.interval "$EVAL_INTERVAL" \
        --run-dir "$DIR"
    code=$?
    if [[ "$(ckpt_epoch "$DIR/latest.pth")" == "$EPOCHS" ]]; then
        log "done (rc=$code, epoch $EPOCHS): $DIR/latest.pth"
        exit 0
    fi
    log "exited rc=$code before epoch $EPOCHS"
    # No checkpoint at all = a startup/config/OOM problem; retrying repeats it.
    [[ -e "$DIR/latest.pth" ]] || { log "ABORT: no checkpoint produced"; exit 1; }
    sleep 60
done
log "ABORT: still failing after 3 attempts"
exit 1

#!/bin/bash
# NAVSIM BEVFusion teacher, 360 degrees: x and y in [-32, 32] m, 100 x 100 BEV (0.64 m).
# Default configs of the navsim-360 branch; same two-stage recipe and step size as
# train_navsim_64m.sh, on 4 GPUs:
#
#   stage 1  lidar/voxelnet.yaml                20 ep, 6/GPU x 4 = 24 per step
#   stage 2  camera+lidar/swint_convfuser.yaml  20 ep, all 8 cameras (CAMS=8, default),
#            2/GPU x 4 x 3 accumulation = 24 per step
#        or  camera+lidar/swint_convfuser_front3.yaml  front 3 cameras (CAMS=3),
#            3/GPU x 4 x 2 accumulation = 24 per step (4/GPU did not fit at 64 m:
#            spconv's index kernels pin ~12.3 GiB of local memory per process on a 4090)
#
# The voxel grid is the 64 m one (800 x 800 x 41), but the +-32 m box holds ~1.6x
# its non-empty voxels (2 sweeps: mean ~120k, max ~165k against ~76k / ~102k), so
# the sparse encoder needs more memory and 6/GPU in stage 1 is unmeasured. Batch
# and accumulation are overridable; keep BS x ACC x GPUs at 24:
#   S1_BS=3 S1_ACC=2 ./train_navsim_360.sh
# Stage-2 warmup is 500 optimizer steps (500 x S2_ACC micro-iterations).
# Stage 2 writes runs/navsim-fusion-360 (8 cameras) or runs/navsim-fusion-360-front3;
# both start from the same stage-1 run.
# Evaluation (navtest, +-32 m) every 5 epochs.
#
#   setsid nohup ./train_navsim_360.sh > runs/navsim-360_chain.log 2>&1 &
#   SMOKE=1 ./train_navsim_360.sh   # 1-epoch dry run of both stages
#
# Re-running resumes: a stage with a final-epoch checkpoint is skipped, and an
# interrupted stage resumes from its latest.pth.
# Stage 2 starts from this grid's stage-1 checkpoint. Do not --load_from a
# front-only fusion checkpoint: the camera vtransform's dx/bx/nx have shape (3,)
# on every grid and load silently onto the wrong one.

set -u
cd "$(dirname "$0")" || exit 9

VENV=${VENV:-/venv/bevfusion}
[[ -d "$VENV/bin" ]] && export PATH=$VENV/bin:$PATH
export NCCL_SOCKET_IFNAME=lo OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
# expandable_segments needs torch >= 2.1; pass PYTORCH_CUDA_ALLOC_CONF= on older torch.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}
NP=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

S=configs/navsim/det/transfusion/secfpn
EPOCHS=20
EVAL_INTERVAL=5
S1_DIR=runs/navsim-lidar-only-360
S1_BS=${S1_BS:-6}; S1_ACC=${S1_ACC:-1}
case "${CAMS:-8}" in
    8) S2_CFG=$S/camera+lidar/swint_convfuser.yaml;        S2_DIR=runs/navsim-fusion-360
       S2_BS=${S2_BS:-2}; S2_ACC=${S2_ACC:-3} ;;
    3) S2_CFG=$S/camera+lidar/swint_convfuser_front3.yaml; S2_DIR=runs/navsim-fusion-360-front3
       S2_BS=${S2_BS:-3}; S2_ACC=${S2_ACC:-2} ;;
    *) echo "CAMS must be 8 or 3" >&2; exit 1 ;;
esac
EXTRA=()
if [[ "${SMOKE:-0}" == 1 ]]; then
    EPOCHS=1
    EVAL_INTERVAL=1
    S1_DIR=runs/_setup_360/smoke_s1
    S2_DIR=runs/_setup_360/smoke_s2_cam${CAMS:-8}
    # Info-file subsets carry no grid, so the 64 m setup's ones work here.
    SMOKE_TRAIN=${SMOKE_TRAIN:-runs/_setup_64m/smoke_train_400.pkl}
    SMOKE_VAL=${SMOKE_VAL:-runs/_setup_64m/smoke_val_64.pkl}
    for f in "$SMOKE_TRAIN" "$SMOKE_VAL"; do
        [[ -e "$f" ]] || { echo "SMOKE: $f not found; set SMOKE_TRAIN / SMOKE_VAL" >&2; exit 1; }
    done
    EXTRA=(--data.train.ann_file "$SMOKE_TRAIN"
           --data.val.ann_file "$SMOKE_VAL" --log_config.interval 5)
fi
LOG=${S2_DIR%/*}/navsim-360_chain.events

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

# run_stage <name> <dir> <config> <init args...>
run_stage() {
    local name=$1 dir=$2 cfg=$3; shift 3
    local init=("$@") attempt code
    if [[ "$(ckpt_epoch "$dir/latest.pth")" == "$EPOCHS" ]]; then
        log "$name: $dir/latest.pth is already epoch $EPOCHS, skipping"
        return 0
    fi
    for attempt in 1 2 3; do
        local start=()
        if [[ -e "$dir/latest.pth" ]]; then
            start=(--resume_from "$dir/latest.pth")
            log "$name attempt $attempt: resuming from $dir/latest.pth"
        else
            start=("${init[@]}")
            log "$name attempt $attempt: fresh start ${start[*]:-}"
        fi
        torchpack dist-run -np "$NP" python tools/train.py "$cfg" \
            "${start[@]}" "${STAGE_ARGS[@]}" "${EXTRA[@]}" \
            --max_epochs "$EPOCHS" \
            --checkpoint_config.max_keep_ckpts -1 \
            --evaluation.interval "$EVAL_INTERVAL" \
            --run-dir "$dir"
        code=$?
        if [[ "$(ckpt_epoch "$dir/latest.pth")" == "$EPOCHS" ]]; then
            log "$name finished (rc=$code, epoch $EPOCHS)"
            return 0
        fi
        log "$name exited rc=$code before epoch $EPOCHS"
        # No checkpoint at all = a startup/config/OOM problem; retrying repeats it.
        [[ -e "$dir/latest.pth" ]] || { log "ABORT: $name produced no checkpoint"; return 1; }
        sleep 60
    done
    log "ABORT: $name still failing after 3 attempts"
    return 1
}

mkdir -p "${S2_DIR%/*}"
echo $$ > "${S2_DIR%/*}/navsim-360_chain.pid"
log "chain start: GPUs $CUDA_VISIBLE_DEVICES (np $NP), epochs $EPOCHS, smoke=${SMOKE:-0}, stage1 ${S1_BS}x${S1_ACC}, stage2 ${CAMS:-8} cams ${S2_BS}x${S2_ACC}"

STAGE_ARGS=(--data.samples_per_gpu "$S1_BS")
(( S1_ACC > 1 )) && STAGE_ARGS+=(--optimizer_config.cumulative_iters "$S1_ACC")
run_stage stage1 "$S1_DIR" "$S/lidar/voxelnet.yaml" || exit 1

STAGE_ARGS=(--data.samples_per_gpu "$S2_BS" --lr_config.warmup_iters $((500 * S2_ACC))
            --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth)
(( S2_ACC > 1 )) && STAGE_ARGS+=(--optimizer_config.cumulative_iters "$S2_ACC")
run_stage stage2 "$S2_DIR" "$S2_CFG" \
    --load_from "$S1_DIR/latest.pth" || exit 1

log "chain done: $S2_DIR/latest.pth"

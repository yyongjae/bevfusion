#!/bin/bash
# Teacher BEV cache for the 360-degree BEVFusion teacher (x, y in +-32 m; 100 x 100
# BEV, 0.64 m cells), same format as cache_navsim_64m.sh:
#   <dir>/manifest.json + samples/<token[:2]>/<token>.npz (uncompressed, fp16 BEV)
#
#   val   -> $OUT/cache_val_360    (navtest, 12,146)
#   train -> $OUT/cache_train_360  (navtrain, 103,288)
# CAMS=3 caches the front-3 teacher (swint_convfuser_front3.yaml) to *_360_front3.
#
# Not cache_{split}_100x100: that name holds the 64 m cache, and --skip-existing
# would keep its files.
#
#   setsid nohup ./cache_navsim_360.sh > runs/cache_360.log 2>&1 &
#
# Teacher rows 50..99 are x = 0..32 m (rows 0..49 are behind the ego). The 200
# proposals cover the whole grid, so forward-only consumers drop pred_boxes_3d with
# x < 0 (raw_* are index-aligned). manifest.json states this and the exact
# to_student_transform; no fix_manifest step is needed.
# Re-running resumes (--skip-existing; npz are written to a temp name then renamed).
# post_center_range is widened (PCR) so every frame keeps all 200 proposals,
# index-aligned with raw_*.

set -u
cd "$(dirname "$0")" || exit 9

VENV=${VENV:-/venv/bevfusion}
[[ -d "$VENV/bin" ]] && export PATH=$VENV/bin:$PATH
export NCCL_SOCKET_IFNAME=lo OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
# expandable_segments needs torch >= 2.1; pass PYTORCH_CUDA_ALLOC_CONF= on older torch.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}
NP=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

# CAMS=8 (default): the 8-camera teacher; CAMS=3: the front-3 one.
case "${CAMS:-8}" in
    8) CFG=configs/navsim/det/transfusion/secfpn/camera+lidar/swint_convfuser.yaml
       CKPT=${CKPT:-runs/navsim-fusion-360/epoch_20.pth}; SFX=360 ;;
    3) CFG=configs/navsim/det/transfusion/secfpn/camera+lidar/swint_convfuser_front3.yaml
       CKPT=${CKPT:-runs/navsim-fusion-360-front3/epoch_20.pth}; SFX=360_front3 ;;
    *) echo "CAMS must be 8 or 3" >&2; exit 1 ;;
esac
PCR=(--model.heads.object.bbox_coder.post_center_range "[-1000.0,-1000.0,-1000.0,1000.0,1000.0,1000.0]")
OUT=${OUT:-/workspace/teacher_cache/bevfusion}
LOGDIR=runs/cache_$SFX
mkdir -p "$LOGDIR" "$OUT"
EVENTS=$LOGDIR/chain.events
log() { echo "[$(TZ=Asia/Seoul date '+%F %T KST')] $*" | tee -a "$EVENTS"; }

for split in ${SPLITS:-val train}; do
    dir=$OUT/cache_${split}_$SFX
    for attempt in 1 2 3; do
        log "$split: attempt $attempt on $NP GPUs -> $dir"
        torchpack dist-run -np "$NP" python tools/cache_teacher_bev.py "$CFG" "$CKPT" \
            --cache-dir "$dir" --split "$split" --skip-existing "${PCR[@]}" \
            > "$LOGDIR/${split}_attempt${attempt}.log" 2>&1
        code=$?
        log "$split: exit $code"
        [[ $code == 0 ]] && break
        sleep 30
    done
    if [[ $code != 0 ]]; then
        log "$split: FAILED after 3 attempts"
        exit 1
    fi
done
log "ALL DONE"

#!/usr/bin/env bash
# BEVFusion teacher on Bench2Drive, 2 Hz (Mask2Map-B2D frames), 4 GPUs:
#   stage 1  LiDAR-only, 20 epochs    -> $LIDAR_DIR/epoch_20.pth
#   stage 2  camera + LiDAR, 6 epochs -> $FUSION_DIR/epoch_6.pth (the teacher)
# Stage 2 starts only if stage 1 exited 0 and wrote epoch_20.pth with finite
# weights and a last validation mAP > 0.
#
#   tools/bench2drive/train_2hz.sh
#   RESUME_FROM=runs/b2d-2hz-lidar/epoch_11.pth tools/bench2drive/train_2hz.sh   # continue stage 1
#
# Env: BEVFUSION_ENV (conda env prefix), LIDAR_DIR, FUSION_DIR, NGPU.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PATH=${BEVFUSION_ENV:-$HOME/miniconda3/envs/bevfusion}/bin:$PATH OMP_NUM_THREADS=4

L=${LIDAR_DIR:-runs/b2d-2hz-lidar}
F=${FUSION_DIR:-runs/b2d-2hz-fusion}
N=${NGPU:-4}
mkdir -p "$L" "$F"

resume=()
log=$L/train.out
if [ -n "${RESUME_FROM:-}" ]; then
    resume=(--resume_from "$RESUME_FROM")
    log=$L/train_resume_$(basename "$RESUME_FROM" .pth).out
fi

echo "$(date '+%F %T') stage 1 (LiDAR) start ${RESUME_FROM:+(resume from $RESUME_FROM)}"
torchpack dist-run -np "$N" python tools/train.py \
    configs/bench2drive/det/transfusion/secfpn/lidar/voxelnet.yaml \
    "${resume[@]}" --run-dir "$L" > "$log" 2>&1
rc=$?
echo "$(date '+%F %T') stage 1 exit $rc"
if [ $rc -ne 0 ] || [ ! -f "$L/epoch_20.pth" ]; then
    echo "stage 1 did not finish; not starting stage 2"
    exit 1
fi

CUDA_VISIBLE_DEVICES="" python - "$L" <<'EOF'
import glob, json, sys, torch
run = sys.argv[1]
sd = torch.load(f"{run}/epoch_20.pth", map_location="cpu")["state_dict"]
bad = [k for k, v in sd.items() if v.is_floating_point() and not torch.isfinite(v).all()]
vals = [json.loads(l) for f in sorted(glob.glob(f"{run}/*.log.json")) for l in open(f) if '"mode": "val"' in l]
mAP = vals[-1]["bbox_B2D/mAP"] if vals else 0.0
print(f"epoch_20: {len(bad)} non-finite tensors, last val mAP {mAP:.4f}")
sys.exit(1 if bad or mAP <= 0 else 0)
EOF
if [ $? -ne 0 ]; then
    echo "stage 1 checkpoint failed the sanity check; not starting stage 2"
    exit 1
fi

echo "$(date '+%F %T') stage 2 (fusion) start"
torchpack dist-run -np "$N" python tools/train.py \
    configs/bench2drive/det/transfusion/secfpn/camera+lidar/swint_convfuser.yaml \
    --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth \
    --load_from "$L/epoch_20.pth" \
    --run-dir "$F" > "$F/train.out" 2>&1
echo "$(date '+%F %T') stage 2 exit $?"

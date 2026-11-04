# BEVFusion on Bench2Drive

This branch trains BEVFusion on the [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
Base set (1000 CARLA clips) as the **BEV distillation teacher** for VAD and
HiP-AD on Bench2Drive. Its BEV is exactly VAD-B2D's, so the teacher's BEV
features map onto VAD's `bev_embed` by a transpose and onto HiP-AD's
lidar-frame sample points by `grid_sample`.

Data, calibration and camera input are aligned with the Mask2Map-B2D map
teacher (`Mask2Map_b2d`: `M2M_b2d_r50_1Phase_12ep.py`,
`tools/b2d/create_b2d_infos.py`). This covers the same 2 Hz frame set and
split, the same LSS grid and depth bins, and 6 cameras in its order at 0.5
scale (section 4).

The port replaces the March 2026 one (commit 7fd4d69). That version loaded the
official `.laz` clouds with `SwapLiDARXY`, which leaves every point 1.84 m too
high and 0.39 m behind the boxes and `lidar2image` (0 points inside vehicle
boxes, 15-28 m median camera depth error). Its converter also re-implemented
the visibility filter wrongly and kept ~15% of the reference GT boxes.
Checkpoints from that version should not be reused.

---

## 1. Environment

The `bevfusion` conda env on the A6000 server follows `docs/NAVSIM.md`
section 1 (python 3.8, torch 1.10.2+cu113, mmcv-full 1.4.0, mmdet 2.20.0,
conda cuda-toolkit 11.3.1 + gcc 9.5, `TORCH_CUDA_ARCH_LIST="8.6"`,
`python setup.py develop`), plus:

```bash
E=~/miniconda3/envs/bevfusion
# .laz reading. lazrs 0.6.3 has no cp38 wheel; 0.6.1 does.
$E/bin/pip install "laspy[lazrs]" "lazrs==0.6.1" huggingface_hub
# unpinned opencv-python pulls 5.x, which expects numpy 2
$E/bin/pip install "opencv-python==4.9.0.80"
# pip's mpi4py builds against the system OpenMPI; torchpack runs the env's
PATH=$E/bin:$PATH MPICC=$E/bin/mpicc \
    $E/bin/pip install --no-cache-dir --force-reinstall --no-deps \
    --no-binary mpi4py "mpi4py==3.1.4"
```

---

## 2. Data

### Download

```bash
python tools/download_bench2drive.py --root /data3/yongjae/bench2drive \
    --file-list /path/to/Bench2Drive/docs/bench2drive_base_1000.json
ln -s /data3/yongjae/bench2drive data/bench2drive
```

It fetches the HD maps and the 1000 clips from HuggingFace
(`rethinklab/Bench2Drive`, 335 GB of tarballs), checks each against the sha256
in the official file list, unpacks it into `v1/` and deletes the tarball. It
can be resumed. One archive is misnamed upstream:
`VehicleTurningRoutePedestrian_Town15_Route523_Weathe.tar.gz` unpacks to
`..._Weather2/`, so the script takes the folder from the archive's contents.

Result: 1000 clips, 247,656 frames, the same frame count for every sensor of
every clip.

```
data/bench2drive/            -> /data3/yongjae/bench2drive
    v1/<Scenario>_<Town>_Route<N>_Weather<M>/
        anno/ lidar/ camera/{rgb,depth,...}_<cam>/ expert_assessment/ radar/
    maps/Town*_HD_map.npz
    infos_2hz/b2d_infos_{train,val}.pkl   # configs' default: Mask2Map's frames
    infos/b2d_infos_{train,val}.pkl       # 10 Hz, prepare_B2D's (VAD / HiP-AD)
```

### Info files

```bash
python tools/create_data.py bench2drive \
    --root-path data/bench2drive --out-dir data/bench2drive/infos \
    --split-file /path/to/Bench2DriveZoo/data/splits/bench2drive_base_train_val_split.json \
    --workers 16 --max-sweeps 10
```

Output: **234,769 train frames (950 clips) and 12,806 val frames (50
clips)**. The train count is the `234769` in HiP-AD's
`hipad_b2d_stage1.py:11`. The pkls are 3.0 GB and 178 MB. With `/data3`
busy, the run took 2.4 h on 16 workers.

Per-frame content is **bit-identical** to Bench2DriveZoo's
`mmcv/datasets/prepare_B2D.py`, the infos VAD, UniAD and HiP-AD train on.
The visibility helpers and frame loop are verbatim copies. This was checked on
21 clips from all 12 towns (4,821 frames, 159k arrays, 0 mismatches,
including runs forced to drop frames). Val follows the split file's order
(50 clips) and train is every other clip, sorted. Two keys are added:

- `lidar_path`: `v1/<clip>/lidar/NNNNN.laz`.
- `sweeps`: up to 10 previous raw frames, most recent first, each with
  `sensor2lidar_{rotation,translation}` (previous info-LiDAR frame -> current)
  and `time_lag` (0.1 s per frame).

`Bench2DriveDataset` also reads the reference pkls as they are. It falls back
to the fixed `.laz` path and then has no sweeps.

**2 Hz set (the configs' default, `info_root: data/bench2drive/infos_2hz/`)**:

```bash
python tools/create_data.py bench2drive \
    --root-path data/bench2drive --out-dir data/bench2drive/infos_2hz \
    --split-file /path/to/Bench2DriveZoo/data/splits/bench2drive_base_train_val_split.json \
    --workers 24 --max-sweeps 10 --keep-empty-frames --frame-interval 5
```

This gives **47,358 train / 2,584 val frames**, the same frame set as
Mask2Map-B2D's `create_b2d_infos.py`: every frame with `frame_idx % 5 == 0`
in every clip, on the same split. The run took 36 min.
- **`--keep-empty-frames`** adds the 72 frames where no box passes the
  visibility filter, which the reference drops. They get empty GT and do not
  change any other frame. Those 72 are mostly frame 0; 71 are in train and 1
  in val.
- **`--frame-interval`** selects frames after the whole clip is converted.
  Walker speed is measured from the previously converted frame, so
  subsampling first would make it about 5x too large.

Every 2 Hz frame is identical to the same frame of the 10 Hz set. Tokens stay
`v1/<clip>_<frame>` (VAD / HiP-AD). Mask2Map's are `<clip>_<frame:05d>`.

---

## 3. Coordinate conventions (verified against the data)

| | Axes | Origin |
|---|---|---|
| raw `lidar/*.laz` | CARLA left-handed ego: x forward, y right, z up | ego, on the ground |
| info "lidar" frame (`gt_boxes`, `lidar2ego`, `lidar2image`) | x right, y forward, z up | LIDAR_TOP, 1.84 m up, 0.39 m behind the ego origin |

`LoadBench2DrivePoints` maps raw points with
`inv(lidar2ego) @ [x, -y, z, 1]`, i.e. `(x, y, z) -> (y, x + 0.39, z - 1.84)`.
It then moves sweeps into the key frame with `sensor2lidar_*` and outputs
`[x, y, z, 0, dt]` (the files carry no intensity).

It also drops the ego car's own body. That is a constant 5,626 returns in
every frame, at raw `|x| < 2.35, |y| < 0.85, 0.87 < z < 1.46`, removed with
the box `(2.5, 1.0, 2.0)`.

After the full train/test pipeline on real frames:

- every GT box with `num_points > 0` contains key-frame points (median 108-244);
- LiDAR projected through `lidar2image` / `img_aug_matrix` matches the
  B2D depth PNGs to 0.25-0.27 m median per camera (uint8 metre rounding);
- sweeps align static structure to 5-10 cm nearest-neighbour
  (sub-mm point-to-plane) against 0.2-0.9 m uncompensated;
- `TransFusionHead` targets put `heatmap[label, x_idx, y_idx]` at every box
  centre (448/448).

`gt_boxes` are `[x, y, z_gravity, w, l, h, yaw, vx, vy]` with the
old-mmdet3d yaw (`-heading - pi/2`), which is BEVFusion's own convention,
loaded with `origin=(0.5, 0.5, 0.5)`.

**Against Mask2Map-B2D**, comparing its `frame_info` with this pipeline's
output on val frames:
- `lidar2ego`, `lidar2camera` (6 cameras), the intrinsics and `points2lidar`
  agree to 2e-16.
- The image transform as fed to the network (`img_aug_matrix @ lidar2image`)
  agrees with Mask2Map's 0.5-scaled `lidar2img` to 6e-5. The only difference
  is the 2-row top crop, accounted for.
- The camera order is the same: FRONT, FRONT_RIGHT, FRONT_LEFT, BACK,
  BACK_LEFT, BACK_RIGHT.
- Every LiDAR point kept here is one of Mask2Map's. Its cloud has the 5,626
  ego-body returns on top.

---

## 4. The BEV grid (identical to VAD-B2D)

| | VAD-B2D | this teacher |
|---|---|---|
| x (lateral, + right) | [-15, 15], 200 cells of 0.15 m | same |
| y (longitudinal, + forward) | [-30, 30], 200 cells of 0.30 m | same |
| tensor | `bev_embed` (H*W, B, C), q = h*200 + w, h <-> y, w <-> x | `[B, C, X, Y]`, index 0 at the range min |

Sources: `VAD_base_e2e_b2d.py:9,149-150`; `encoder.py:63-70,103-108`; HiP-AD
`hipad_b2d_stage1.py:57` uses the same range and has no dense BEV.
Mask2Map-B2D's LSS uses the same xbound / ybound / zbound
(`[-15,15,0.075]`, `[-30,30,0.15]`, `[-10,10,20]`, /2). Its `BaseTransform`
is BEVFusion's, and it returns the BEV permuted to `[B, C, Y, X]`
(`modules/encoder.py:211`).

```python
# teacher T: [B, C, 200 (x), 200 (y)]
vad_tokens = T.permute(3, 2, 0, 1).reshape(200 * 200, B, C)   # == bev_embed (HW, bs, C)
# Mask2Map LSS BEV / BEV seg (bev_h = y rows, bev_w = x columns):
m2m_bev = T.permute(0, 1, 3, 2)
# HiP-AD / any lidar-frame point (x, y):
grid = torch.stack([(y + 30) / 60 * 2 - 1, (x + 15) / 30 * 2 - 1], -1)
feat = F.grid_sample(T, grid, align_corners=False)
```

How each branch reaches 200 x 200:

| | setting | output |
|---|---|---|
| LiDAR | voxel `[0.01875, 0.0375, 0.25]`, sparse `[1600, 1600, 41]`, /8 | `[B, 256, 200, 200]` |
| camera (DepthLSS) | xbound `[-15, 15, 0.075]`, ybound `[-30, 30, 0.15]`, downsample 2 | `[B, 80, 200, 200]` |
| ConvFuser / SECONDFPN | | `[B, 256 / 512, 200, 200]` |
| TransFusion | grid `[1600, 1600, 41]`, out_size_factor 8 | heatmap `[B, 9, 200, 200]` |

**z is the one deliberate difference.** VAD's `[-2, 2]` would drop every
return on traffic lights, whose heads sit 3.3-5.4 m above the sensor and are an
evaluated class, and 2.8% of the ROI points. The teacher uses `[-4, 6]`. With
the ground at -1.84, that keeps it 4 sigma inside the N(0, 0.5) z-translation
augmentation; `[-3, 5]` lost the whole ground in 1.5% of augmented samples.
`[-4, 6]` keeps 100% of ROI points on hilly Town13/15. At 0.25 m it is still
40 cells, so the shapes above do not change.

Other settings:
- **Images**: as Mask2Map-B2D, the full 1600 x 900 view at 0.5 scale
  (800 x 450, with the top 2 rows cropped so the height divides by 32;
  Mask2Map pads to 480 instead). There is no image-plane augmentation, as in
  Mask2Map. BEVFusion's default 256 x 704 crop would cut the top of the view,
  which hides traffic lights closer than ~48 m.
- **Sweeps**: 4 previous frames (0.4 s, about nuScenes' 0.45 s), for velocity.
- `dbound [1, 35, 0.5]` (D = 68), Mask2Map's. The farthest BEV corner is
  33.5 m away.
- The LiDAR voxel z range `[-4, 6]` has no Mask2Map counterpart, since
  Mask2Map has no LiDAR encoder; its `[-10, 10]` is the LSS z bound above.
  Every ROI return lies inside `[-4, 6]`.

---

## 5. Training

Two stages, following upstream BEVFusion. The configs live in
`configs/bench2drive/`: the shared data, pipelines and eval are in
`default.yaml`, and the shared LiDAR encoder and head in
`det/transfusion/secfpn/default.yaml`.

```bash
export PATH=~/miniconda3/envs/bevfusion/bin:$PATH
# stage 1 -- LiDAR only (20 epochs)
torchpack dist-run -np 4 python tools/train.py \
    configs/bench2drive/det/transfusion/secfpn/lidar/voxelnet.yaml \
    --run-dir runs/b2d-lidar

# stage 2 -- camera + LiDAR, the teacher (6 epochs)
torchpack dist-run -np 4 python tools/train.py \
    configs/bench2drive/det/transfusion/secfpn/camera+lidar/swint_convfuser.yaml \
    --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth \
    --load_from runs/b2d-lidar/latest.pth \
    --run-dir runs/b2d-fusion

# camera only (optional baseline)
torchpack dist-run -np 4 python tools/train.py \
    configs/bench2drive/det/transfusion/secfpn/camera/swint.yaml \
    --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth \
    --run-dir runs/b2d-camera

# both stages in one go, with a sanity gate between them
# (RESUME_FROM=runs/b2d-2hz-lidar/epoch_N.pth continues stage 1)
tools/bench2drive/train_2hz.sh

# evaluation (tools/test.py now takes the same --key value overrides)
torchpack dist-run -np 4 python tools/test.py <config> runs/b2d-fusion/latest.pth --eval bbox
```

Measured with a smoke run on the 2 Hz set: 296 iterations per stage, then
the full 2,584-frame val. Setup: 4 x RTX A6000, bs 4/GPU (2,960 iters per
epoch), fp16, sweeps 4, 800 x 448 images.

| stage | s/iter | data_time | GPU mem (nvidia-smi) | epoch incl. val | schedule |
|---|---|---|---|---|---|
| LiDAR | 0.91 | 0.015 s | 22.8 GB | 45 + 2.3 = 47 min | 20 ep ~ 15.7 h |
| fusion (`--load_from` LiDAR) | 1.82 | 0.05 s | 40.5 GB | 90 + 3.3 = 93 min | 6 ep ~ 9.3 h |

Both stages together take about 25 h. Even the smoke checkpoints reach val
mAP 0.112 (LiDAR) and 0.207 (fusion). Training on the 10 Hz set
(`--info_root data/bench2drive/infos/`, 14,674 iters per epoch) takes 5x
longer per epoch. Validation there (12.8k frames) takes about 11 min
(LiDAR) and 16 min (fusion).

Notes:

- **Disk.** `/data3` is a spinning disk. Measured reads are 319 files/s cold
  and 5,700 files/s from page cache. A 2 Hz fusion iteration reads ~176 files
  (16 x (5 `.laz` + 6 jpg)), about 0.55 s cold, so it stays below GPU time
  even uncached. Pre-reading the set takes about 30 min (~520k files):
  ```bash
  python - <<'PY'
  import os, pickle
  from concurrent.futures import ThreadPoolExecutor
  root = "data/bench2drive"
  files = set()
  for split in ("train", "val"):
      for i in pickle.load(open(f"{root}/infos_2hz/b2d_infos_{split}.pkl", "rb")):
          files |= {i["lidar_path"], *[s["data_path"] for s in i["sweeps"][:4]]}
          files |= {f"{i['folder']}/camera/{c}/{i['frame_idx']:05d}.jpg" for c in
                    ("rgb_front", "rgb_front_right", "rgb_front_left", "rgb_back", "rgb_back_left", "rgb_back_right")}
  with ThreadPoolExecutor(32) as ex:
      list(ex.map(lambda f: open(os.path.join(root, f), "rb").read(), sorted(files)))
  PY
  ```
- **Fix the Swin-T checkpoint once after downloading it.**
  `swint-nuimages-pretrained.pth` already uses mmdet key names, so
  `convert_weights: true` renames `patch_embed.proj` -> `projection` a second
  time. The patch embedding then silently stays at random init (upstream
  BEVFusion has the same bug). Renaming the keys back makes all 187 backbone
  tensors load:
  ```bash
  python -c "import torch,collections as c; p='pretrained/swint-nuimages-pretrained.pth'; k=torch.load(p,map_location='cpu'); \
  k['state_dict']=c.OrderedDict((n.replace('patch_embed.projection.','patch_embed.proj.'),v) for n,v in k['state_dict'].items()); torch.save(k,p)"
  ```
- `samples_per_gpu <= 8`: spconv indexes `B * 1600 * 1600 * 41` in int32.
- Upstream code left as is, harmless with these configs:
  - `HungarianAssigner3D` crashes on a sample with no GT. `filter_empty_gt`
    keeps such samples out of training, so leave it on.
  - `GridMask` would treat CHW tensors as HWC if `prob > 0`; its prob is 0.
  - The LSS frustum is endpoint-aligned rather than token-centred, a shift
    of at most half a stride-8 cell.
- No CBGS: balancing would mostly repeat the rare `others` frames.
- Fusion peaks at 40.5 of 48 GB at bs 4 with 800 x 448 images.
- `sweeps_num` must be the same in both stages (`--sweeps_num N` overrides it).
- The fp16 loss scale collapses to 8 over the first ~20 iterations, because
  the heatmap head has no prior-bias init (upstream). It recovers, and the
  overfit check below converged.

### fp16 stability (why the configs look the way they do)

The first two LiDAR runs diverged to NaN: at epoch 7 at lr 1e-4, and at epoch
11 after the LR was halved to 5e-5. An instrumented resume from the last good
checkpoint traced the chain:

1. The head's tensors grow over training (shared_conv weight norm 6.9 -> 36
   from epoch 1 to 10).
2. The decoder attention scores q.k^T, computed in fp16, passed 65504 and gave
   +inf, then a NaN softmax.
3. The BN1d prediction heads spread that one NaN query to the whole GPU
   batch, so the step was skipped.
4. torch 1.10's GradScaler halves the scale on every skip with no floor.
   - At small scales the fp16 backward underflows and damages the weights.
   - At scale <= 2^-128, inv_scale is inf, and zero gradients unscale to NaN
     without setting found_inf. One step then made every weight NaN.

What is in place now:
- **fp32 attention and head.** `MultiheadAttention` runs in fp32 under
  autocast. `TransFusionHead(fp32: true)` runs the whole head in fp32: its
  heatmap conv sits on shared_conv with no norm in between and was the next
  closest to overflow, at 14x headroom. The rest of the network keeps >= 50x
  headroom in fp16.
- **Loss-scale floor.** `fp16.min_loss_scale: 1.0` (FlooredFp16OptimizerHook)
  stops the scale from collapsing, and the scale is logged as `loss_scale`.
- **`NonFiniteGuardHook`.** It checks weights and buffers every 50 iterations
  and at epoch end.
  - NaN BN running stats on one rank are copied from a clean rank.
  - Non-finite weights, or 20 NaN losses in a row, abort the run.
- **Rollback.** Every epoch is checkpointed, so a run can roll back.

The LR (5e-5 LiDAR, 1e-4 fusion) is also scaled to the batch of 16; BEVFusion's
values are for 32.

### Results (2 Hz val, 2,584 frames, BEV ROI)

`runs/b2d-2hz-lidar/epoch_20.pth` (LiDAR) and `runs/b2d-2hz-fusion/epoch_6.pth`
(fusion teacher):

| | mAP | NDS | mATE | mASE | mAOE | mAVE | car | van | truck | bicycle | sign | cone | light | ped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LiDAR, 20 ep | 0.711 | 0.644 | 0.298 | 0.217 | 0.245 | 0.994 | 0.936 | 0.793 | 0.297 | 0.979 | 0.906 | 0.932 | 0.197 | 0.793 |
| fusion, +6 ep | **0.758** | **0.681** | 0.231 | 0.227 | 0.258 | 0.942 | 0.939 | 0.916 | 0.494 | 0.981 | 0.912 | 0.929 | 0.388 | 0.793 |

AP is at 2 m. The camera doubles traffic-light AP: LiDAR sees few lights
because of its +10 degree upper field of view. Car AP is near its 0.878-0.889
ceiling (see section 6). Wall time on 4 x A6000: LiDAR ~0.92 s/iter, fusion
~1.85 s/iter.

---

## 6. Evaluation protocol

`Bench2DriveDataset.evaluate` is the students' nuScenes-styled metric:
centre distance 0.5/1/2/4 m, TP at 2 m, NDS = (5 mAP + sum(1 - TP err)) / 9,
over 8 classes (all 9 are trained, `others` is not evaluated). Configs limit
it to the BEV. `class_range` is `[15, 30]` for every class and
`eval_cfg.point_cloud_range` is set, and predictions go through the same
filter as GT, so nothing outside the ROI is scored or missed.

VAD reports its own numbers with `class_range` 50/40/30, no
`point_cloud_range` and `score_thresh: 0.2`. Set those three keys to reproduce
that protocol. It charges any ±15/±30 m model for GT it cannot see.

Training GT drops boxes with `num_points == 0`, as VAD and HiP-AD do. Eval
GT keeps them, as theirs does, so recall has a ceiling: car AP at most 0.889
on val.

Chain check: feeding GT back as predictions gives AP 1 and zero TP errors. A
LiDAR-only overfit on 205 frames reaches mAP 0.533 / NDS 0.482, against a
ceiling of 0.6125 / 0.618 for that subset.

---

## 7. Changes to shared code

- `mmdet3d/datasets/pipelines/loading.py`: new `LoadBench2DrivePoints`.
- `mmdet3d/datasets/pipelines/transforms_3d.py`: `SwapLiDARXY` docstring now
  marks it deprecated. It is kept so old configs still build.
- `mmdet3d/models/fusion_models/bevfusion.py`: a `return_raw_outputs` model
  flag, default `true`, so nuScenes and NAVSIM behave as before. B2D sets it
  `false` so validation does not keep a dense heatmap per frame (~9 GB).
- `tools/test.py`: accepts torchpack `--key value` overrides like
  `tools/train.py` (`parse_known_args` + `configs.update`).

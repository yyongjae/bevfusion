# BEVFusion on Bench2Drive

This branch trains BEVFusion on the [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
Base set (1000 CARLA clips) as the **BEV distillation teacher** for VAD and
HiP-AD on Bench2Drive. Its BEV is exactly VAD-B2D's, so the teacher's BEV
features map onto VAD's `bev_embed` by a transpose and onto HiP-AD's
lidar-frame sample points by `grid_sample`.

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
    infos/b2d_infos_{train,val}.pkl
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

---

## 4. The BEV grid (identical to VAD-B2D)

| | VAD-B2D | this teacher |
|---|---|---|
| x (lateral, + right) | [-15, 15], 200 cells of 0.15 m | same |
| y (longitudinal, + forward) | [-30, 30], 200 cells of 0.30 m | same |
| tensor | `bev_embed` (H*W, B, C), q = h*200 + w, h <-> y, w <-> x | `[B, C, X, Y]`, index 0 at the range min |

Sources: `VAD_base_e2e_b2d.py:9,149-150`; `encoder.py:63-70,103-108`; HiP-AD
`hipad_b2d_stage1.py:57` uses the same range and has no dense BEV.

```python
# teacher T: [B, C, 200 (x), 200 (y)]
vad_tokens = T.permute(3, 2, 0, 1).reshape(200 * 200, B, C)   # == bev_embed (HW, bs, C)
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
- **Images**: 6 cameras at HiP-AD's B2D input, 640 x 352 (resize 0.40 of
  1600 x 900, top 8 rows cropped; train U(0.40, 0.47)). BEVFusion's default
  256 x 704 crop cuts the top of the view, which hides traffic lights
  closer than ~48 m.
- **Sweeps**: 4 previous frames (0.4 s, about nuScenes' 0.45 s), for velocity.
- `dbound [1, 40, 0.5]`, since the farthest BEV corner is 33.5 m away.

---

## 5. Training

Two stages, following upstream BEVFusion. The configs live in
`configs/bench2drive/`: the shared data, pipelines and eval are in
`default.yaml`, and the shared LiDAR encoder and head in
`det/transfusion/secfpn/default.yaml`.

```bash
export PATH=~/miniconda3/envs/bevfusion/bin:$PATH
# stage 1 -- LiDAR only (10 epochs)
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

# evaluation (tools/test.py now takes the same --key value overrides)
torchpack dist-run -np 4 python tools/test.py <config> runs/b2d-fusion/latest.pth --eval bbox
```

Measured on 4 x RTX A6000 (bs 4/GPU, fp16, warm page cache):

| stage | s/iter | GPU mem (peak) | epoch (14,674 iters) | schedule |
|---|---|---|---|---|
| LiDAR, sweeps 4 | 0.94 | 22.5 GB | 3.8 h | 10 ep ~ 40 h incl. val |
| fusion, sweeps 4 | 1.48 | 36.1 GB | 6.0 h | 6 ep ~ 38 h incl. val |
| (LiDAR / fusion, sweeps 0) | 0.45 / 1.06 | | 1.8 / 4.3 h | |

Validation (~13k frames) takes about 11 min for LiDAR-only and 16 min for
fusion. Things to keep in mind:

- **Warm the page cache first.** `/data3` is a spinning disk. Reading cold
  costs 1.2 s per LiDAR sample and 3.5 s per fusion sample, against the 0.06 s
  of `data_time` budget per sample. LiDAR plus RGB is about 62-88 GB, and the
  machine has 503 GB of RAM:
  ```bash
  find data/bench2drive/v1/ \( -path '*/lidar/*' -o -path '*/camera/rgb_*' \) -type f -print0 \
      | xargs -0 -P 8 cat > /dev/null
  ```
- `samples_per_gpu <= 8`: spconv indexes `B * 1600 * 1600 * 41` in int32.
- No CBGS. B2D is 10 Hz (~235k highly correlated train frames, the set VAD
  and HiP-AD train on), and balancing would mostly repeat `others` frames.
- `sweeps_num` must be the same in both stages (`--sweeps_num N` overrides it).
- The fp16 loss scale collapses to 8 over the first ~20 iterations, because
  the heatmap head has no prior-bias init (upstream). It recovers, and the
  overfit check below converged.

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

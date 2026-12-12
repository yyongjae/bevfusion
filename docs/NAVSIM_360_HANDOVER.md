# NAVSIM 360° BEVFusion 인수인계 가이드 (`navsim-360` 브랜치)

자세한 배경·측정값은 `docs/NAVSIM.md`. 이 문서는 "어디를 고치면 되는가"만 정리한다.
줄 번호는 이 브랜치 작성 시점 기준이며, key 이름으로 찾는 것이 안전하다.

## 0. 이 브랜치의 기본값

| 항목 | 값 |
|---|---|
| BEV 범위 | x(전방) · y(좌측) 모두 [-32, 32] m, 360° |
| voxel / 격자 | 0.08 m → sparse 800×800×41 → head 100×100 (0.64 m 셀) |
| 카메라 | 8대 전부 (F0, L0, R0, L1, R1, L2, R2, B0). 전방 3대 버전은 `swint_convfuser_front3.yaml` |
| 증강 | flip 좌우·앞뒤 모두, yaw ±45°, scale 0.9–1.1, translate 0.5 |
| 카메라 FOV 라벨 필터 | 꺼짐 (`camera_fov.enabled: false`) |

front-only 설정(전방 0–64 m)은 `*_64m.yaml` / `train_navsim_64m.sh`로 이 브랜치에도 그대로 남아 있고,
`navsim-100x100-cache` 브랜치와 완전히 같은 config로 resolve된다.

## 1. BEV range를 바꾸려면

config는 torchpack이 상위 디렉토리의 `default.yaml`부터 차례로 합친 뒤 `${...}`를 치환한다.
단, **`lidar/voxelnet.yaml`과 `camera/swint.yaml`은 model 블록 전체를 자체적으로 복사해 갖고 있어서**
`camera+lidar/default.yaml`을 고쳐도 반영되지 않는다. 아래 표의 해당 파일을 각각 고쳐야 한다.

경로 약어: `D` = `configs/navsim/default.yaml`, `S` = `configs/navsim/det/transfusion/secfpn`

| 무엇 | 위치 | 규칙 |
|---|---|---|
| **`point_cloud_range`** (기준값) | `D` `point_cloud_range` (36행) | 여기만 바꾸면 voxelize 범위, head `pc_range`, `train_cfg.point_cloud_range`, Points/ObjectRangeFilter가 `${}`로 따라온다 |
| 평가 범위 | `D` `eval_cfg.point_cloud_range` (120행) | **literal 값이라 직접 맞춰야 함** |
| 클래스별 평가 거리 | `D` `eval_cfg.class_range` (155–162행) | 축별 `[|x|, |y|]` 최대값 |
| 제안(query) 영역 제한 | `D` `bev_roi` (42행) | `null` = 격자 전체. 지정하면 평가 범위도 같은 박스로 |
| voxel 크기 | `D` `voxel_size` (70행) | 바꾸면 아래 `sparse_shape`/`grid_size` 재계산 |
| `sparse_shape` | `S/camera+lidar/default.yaml` 84행, `S/lidar/voxelnet.yaml` 157행 | `[X/vx, Y/vy, Z/vz + 1]` → 지금 `[800, 800, 41]` |
| `grid_size` (train_cfg, test_cfg) | `S/camera+lidar/default.yaml` 139·165행, `S/lidar/voxelnet.yaml` 209·235행, `S/camera/swint.yaml` 253·279행 | `sparse_shape`와 같은 값 |
| head 격자 크기 | `out_size_factor: 8` (위 grid_size 옆) | head 격자 = 범위 / voxel / 8 → 64/0.08/8 = **100** |
| 카메라 BEV 범위 | `S/camera+lidar/default.yaml` `xbound`/`ybound` 59–60행, `S/camera/swint.yaml` 202–203행 | `[min, max, step]`, (max-min)/step/`downsample`(2) = LiDAR head 격자(100)와 **반드시 같아야** ConvFuser가 맞음 |
| 카메라 깊이 범위 | 같은 블록 `dbound` (`[1, 50, 0.5]`) | 최대값 ≥ 카메라에서 BEV 모서리까지 거리 (지금 ~44 m) |
| 예측 박스 허용 범위 | `post_center_range`: `S/camera+lidar/default.yaml` 179행, `S/lidar/voxelnet.yaml` 249행, `S/camera/swint.yaml` 293행 | 범위보다 ~5 m 넓게 (지금 ±37) |
| voxel 개수 상한 | `max_voxels`: `S/camera+lidar/default.yaml` 80행, `S/lidar/voxelnet.yaml` 153행 | 면적에 비례. 64×64 m에서 최악 ~190k → `[240000, 240000]` |

예) ±64 m 360°로 넓힐 때: `point_cloud_range [-64,-64,-3,64,64,5]`, `eval_cfg` 동일,
`class_range [64,64]`, `sparse_shape`/`grid_size [1600,1600,41]` (head 200×200),
`xbound`/`ybound [-64,64,0.32]`(→400/2=200), `dbound` 최대 ≥ ~90, `post_center_range ±69`,
`max_voxels` 약 4배. 메모리·속도도 대략 4배가 된다.

바꾼 뒤에는 resolve된 config를 꼭 찍어 확인한다 (`tools/train.py`와 같은 방식):

```bash
python -c "
from torchpack.utils.config import configs; from mmdet3d.utils import recursive_eval
configs.load('configs/navsim/det/transfusion/secfpn/camera+lidar/swint_convfuser.yaml', recursive=True)
c = recursive_eval(configs); m = c['model']
print(c['point_cloud_range'], m['encoders']['lidar']['backbone']['sparse_shape'],
      m['encoders']['camera']['vtransform']['xbound'], m['heads']['object']['train_cfg']['grid_size'])"
```

## 2. NAVSIM에 맞추며 바꾼 대표 세팅과 위치

| 세팅 | 위치 | 현재 값 / 메모 |
|---|---|---|
| 데이터셋·경로 | `D` `dataset_type`, `dataset_root`, `info_root` | `NavsimDataset`, `data/navsim/`, `data/infos/` |
| 클래스 | `D` `object_classes` | nuPlan 7종 (vehicle, pedestrian, bicycle, traffic_cone, barrier, czone_sign, generic_object) |
| 높이 범위 | `D` `point_cloud_range` z | [-3, 5] (ego 원점이 뒷바퀴 축, 지면 위 ~0.32 m) |
| 사용 카메라 | 각 config의 `camera_names`: `S/camera+lidar/swint_convfuser.yaml`(8대, 기본), `S/camera+lidar/swint_convfuser_front3.yaml`(전방 3대), `S/camera/swint.yaml`(8대) | `D`의 `camera_names`(전방 3대)는 이미지를 안 읽는 `lidar/*.yaml`과 64 m 버전에만 쓰임. 8대는 GPU당 배치 2 |
| 이미지 resize | `D` `augment2d.resize` (90행) | 원본 1920×1080 기준. 평가 0.36667 (=704/1920). 해상도 바꾸면 `704 / 새 폭` |
| 입력 이미지 크기 | `D` `image_size` | `[256, 704]` |
| LiDAR sweep 수 | `D` `sweeps_num` | 2 (NAVSIM은 2 Hz라 1 sweep = 0.5 s) |
| LiDAR 입력 차원 | `D` `load_dim`, `use_dim`, `reduce_beams` | 5, 5, 32. `.pcd`를 직접 읽음 (`loading_utils.load_pcd_point_cloud`) |
| 3D 증강 | `D` `augment3d` (101–104행), `RandomFlip3D` (232행) | front-only로 돌리려면 yaw ±10°, `vertical: false` (`*_64m.yaml` 참고) |
| 카메라 FOV 라벨 필터 | `D` `camera_fov` (55–61행) | 끔. 켜면 카메라에 안 보이는 박스 제거 (`apply_within`으로 영역 제한) |
| NAVSIM 전용 head 처리 | `mmdet3d/models/heads/bbox/transfusion.py` | 작은 5개 클래스 local-max NMS 끔, 비정사각 격자 heatmap target, `_nms` 경계 버그 수정 |
| 배치 | `D` `data.samples_per_gpu` (358행) | 런처가 덮어씀 (아래 3절) |
| lr / optimizer | `S/lidar/voxelnet.yaml` `optimizer` (lr 1e-4), `S/camera+lidar/default.yaml` (lr 2e-4, 카메라 backbone ×0.1) | AdamW, cosine, warmup 500 |
| epoch | 런처의 `EPOCHS=20` (config의 `max_epochs`보다 우선) | 평가는 5 epoch마다 |
| fp16 | 상위 config `fp16.loss_scale: dynamic` | gradient 누적(`cumulative_iters`)은 fp16 경로에서만 동작 |

## 3. 학습 가이드라인

### 3.1 환경
`docs/NAVSIM.md` 1절. conda `bevfusion` (py3.8, torch 1.10.2+cu113, mmcv-full 1.4.0, mmdet 2.20.0) 후
`python setup.py develop`. RTX 5090 등 torch 2 환경은 `setup_fix.md` 참고.

### 3.2 데이터
1. 심볼릭 링크 (**반드시 자르지 않은 360° 원본 `.pcd`**; 전방만 잘린 클라우드면 후방 라벨만 남고 에러도 안 남)
   ```bash
   mkdir -p data/navsim
   ln -s <openscene>/sensor_blobs/trainval data/navsim/sensor_blobs   # 이 서버: /nexus/datasets/NAVSIM/sensor_blobs/trainval
   ln -s <openscene>/sensor_blobs/trainval data/navsim/lidar
   ```
2. info 파일 (`docs/NAVSIM.md` 3절 명령 그대로)
   ```bash
   SF=<navsim>/navsim/planning/script/config/common/train_test_split/scene_filter
   python tools/data_converter/navsim_converter.py \
       --navsim-logs <openscene>/navsim_logs/trainval --sensor-root <openscene>/sensor_blobs/trainval \
       --split trainval --scene-filter $SF/navtrain.yaml --keyframes-only --check-files --workers 24 \
       --lidar-prefix lidar --lidar-ext .pcd --max-sweeps 2 --out data/infos/navsim_infos_train.pkl
   # val: --navsim-logs .../test --sensor-root .../test --split test --scene-filter $SF/navtest.yaml
   #      --out data/infos/navsim_infos_val.pkl
   ```
   → train 103,288 / val 12,146 frame.
3. `pretrained/swint-nuimages-pretrained.pth` (stage 2 카메라 backbone 초기화)

### 3.3 학습 (2 stage, 각 20 epoch, step당 24 샘플)
```bash
SMOKE=1 ./train_navsim_360.sh                      # 1 epoch dry run (SMOKE_TRAIN/SMOKE_VAL로 소형 info 지정)
GPUS=0,1,2,3 setsid nohup ./train_navsim_360.sh > runs/navsim-360_chain.log 2>&1 &
```
- stage 1 LiDAR만: `lidar/voxelnet.yaml` → `runs/navsim-lidar-only-360` (**360° LiDAR 가중치는 여기**)
- stage 2 카메라+LiDAR: 기본 8대 `camera+lidar/swint_convfuser.yaml` → `runs/navsim-fusion-360`.
  `CAMS=3 ./train_navsim_360.sh`면 전방 3대 `swint_convfuser_front3.yaml` → `runs/navsim-fusion-360-front3`.
  둘 다 같은 stage 1 `latest.pth`에서 시작.
- 기본 배치: stage 1 GPU당 6, stage 2 GPU당 2 × 누적 3 (8대) / 3 × 누적 2 (3대). **OOM이면** `GPUS×BS×ACC = 24` 유지하며
  `S1_BS=3 S1_ACC=2 ./train_navsim_360.sh` (stage 2는 `S2_BS`/`S2_ACC`). 360°는 front 64 m보다 voxel이 ~1.6배.
- 다시 실행하면 이어서 학습 (끝난 stage는 skip, 중단된 stage는 `latest.pth`부터, 최대 3회 재시도).
- 환경 변수: `VENV`(기본 `/venv/bevfusion`, 없으면 현재 PATH의 python), torch < 2.1이면 `PYTORCH_CUDA_ALLOC_CONF= ` 로 비워서 실행.

**LiDAR만 학습 (stage 1만)**: `train_navsim_360_lidar.sh`
```bash
GPUS=0,1,2,3 setsid nohup ./train_navsim_360_lidar.sh > runs/navsim-lidar-only-360_chain.log 2>&1 &
BS=3 ACC=2 ./train_navsim_360_lidar.sh             # OOM이면 (GPUS×BS×ACC = 24 유지)
SMOKE=1 ./train_navsim_360_lidar.sh                # 1 epoch dry run
```
결과는 `runs/navsim-lidar-only-360`(위 stage 1과 같은 폴더). 나중에 `train_navsim_360.sh`를 돌리면
stage 1을 건너뛰고 이 체크포인트로 stage 2부터 시작한다.

### 3.4 평가 / teacher 캐싱
```bash
torchpack dist-run -np 4 python tools/test.py configs/navsim/det/transfusion/secfpn/camera+lidar/swint_convfuser.yaml \
    runs/navsim-fusion-360/epoch_20.pth --eval bbox
GPUS=0,1,2,3 OUT=<캐시 경로> setsid nohup ./cache_navsim_360.sh > runs/cache_360.log 2>&1 &
```
캐시는 `$OUT/cache_{val,train}_360/` (전방 3대 teacher는 `CAMS=3` → `cache_*_360_front3`). teacher 행 50–99가 x = 0–32 m(0–49는 후방).
student 좌표계 변환은 `manifest.json`에 기록된다 (`tools/cache_teacher_bev.py`).

### 3.5 주의
- front-only fusion 체크포인트를 360 config에 `--load_from` 하지 말 것 (카메라 vtransform 버퍼 모양이 같아 에러 없이 잘못 로드됨). 항상 같은 격자의 stage 1에서 시작.
- 카메라를 전방 3대로 줄이면 후방 라벨(~41%)은 카메라로 볼 수 없다. fusion은 LiDAR가 보완하지만, 카메라 전용 config를 3대로 돌릴 때는 `--camera_fov.enabled True`를 같이 줄 것.
- `chain_stage2.sh`는 front-only 50×100용이라 이 브랜치에서는 바로 종료된다.
- front-only가 필요하면 `train_navsim_64m.sh` / `*_64m.yaml` 또는 `navsim-100x100-cache` 브랜치.

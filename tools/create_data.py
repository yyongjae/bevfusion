import argparse

from data_converter import nuscenes_converter as nuscenes_converter
from data_converter import bench2drive_converter as bench2drive_converter
from data_converter.create_gt_database import create_groundtruth_database


def nuscenes_data_prep(
    root_path,
    info_prefix,
    version,
    dataset_name,
    out_dir,
    max_sweeps=10,
    load_augmented=None,
):
    """Prepare data related to nuScenes dataset.

    Related data consists of '.pkl' files recording basic infos,
    2D annotations and groundtruth database.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        version (str): Dataset version.
        dataset_name (str): The dataset class name.
        out_dir (str): Output directory of the groundtruth database info.
        max_sweeps (int): Number of input consecutive frames. Default: 10
    """
    if load_augmented is None:
        # otherwise, infos must have been created, we just skip.
        nuscenes_converter.create_nuscenes_infos(
            root_path, info_prefix, version=version, max_sweeps=max_sweeps
        )

        # if version == "v1.0-test":
        #     info_test_path = osp.join(root_path, f"{info_prefix}_infos_test.pkl")
        #     nuscenes_converter.export_2d_annotation(root_path, info_test_path, version=version)
        #     return

        # info_train_path = osp.join(root_path, f"{info_prefix}_infos_train.pkl")
        # info_val_path = osp.join(root_path, f"{info_prefix}_infos_val.pkl")
        # nuscenes_converter.export_2d_annotation(root_path, info_train_path, version=version)
        # nuscenes_converter.export_2d_annotation(root_path, info_val_path, version=version)

    create_groundtruth_database(
        dataset_name,
        root_path,
        info_prefix,
        f"{out_dir}/{info_prefix}_infos_train.pkl",
        load_augmented=load_augmented,
    )


def bench2drive_data_prep(
    root_path,
    out_dir,
    split_file,
    workers=4,
    with_lidar=True,
    max_sweeps=10,
    allow_missing_val=False,
    keep_empty=False,
    frame_interval=1,
):
    """Prepare data related to Bench2Drive dataset.

    Generates b2d_infos_train.pkl and b2d_infos_val.pkl in out_dir, with the
    same per-frame content as Bench2DriveZoo's prepare_B2D.py plus
    ``lidar_path`` and ``sweeps`` (see data_converter/bench2drive_converter.py).

    Args:
        root_path (str): Root path of Bench2Drive dataset (contains v1/).
        out_dir (str): Output directory for info pkl files.
        split_file (str): Path to bench2drive_base_train_val_split.json.
        workers (int): Number of parallel worker processes (one clip each).
        with_lidar (bool): Whether to add lidar_path / sweeps.
        max_sweeps (int): Max previous LiDAR frames per sample.
        allow_missing_val (bool): Skip val clips missing on disk.
        keep_empty (bool): Keep frames with no visible box (empty GT).
        frame_interval (int): Keep frame_idx % N == 0 (5 with keep_empty:
            Mask2Map-B2D's 2 Hz set).
    """
    bench2drive_converter.create_bench2drive_infos(
        data_root=root_path,
        out_dir=out_dir,
        split_file=split_file,
        workers=workers,
        with_lidar=with_lidar,
        max_sweeps=max_sweeps,
        allow_missing_val=allow_missing_val,
        keep_empty=keep_empty,
        frame_interval=frame_interval,
    )


parser = argparse.ArgumentParser(description="Data converter arg parser")
parser.add_argument("dataset", metavar="kitti", help="name of the dataset")
parser.add_argument(
    "--root-path",
    type=str,
    default="./data/kitti",
    help="specify the root path of dataset",
)
parser.add_argument(
    "--version",
    type=str,
    default="v1.0",
    required=False,
    help="specify the dataset version, no need for kitti",
)
parser.add_argument(
    "--max-sweeps",
    type=int,
    default=10,
    required=False,
    help="specify sweeps of lidar per example",
)
parser.add_argument(
    "--out-dir",
    type=str,
    default="./data/kitti",
    required=False,
    help="name of info pkl",
)
parser.add_argument("--extra-tag", type=str, default="kitti")
parser.add_argument("--painted", default=False, action="store_true")
parser.add_argument("--virtual", default=False, action="store_true")
parser.add_argument(
    "--workers", type=int, default=4, help="number of threads to be used"
)
# Bench2Drive specific args
parser.add_argument(
    "--split-file",
    type=str,
    default=None,
    help=(
        "Bench2Drive: path to bench2drive_base_train_val_split.json "
        "(required; e.g. Bench2DriveZoo/data/splits/"
        "bench2drive_base_train_val_split.json). No default: the split is "
        "not shipped with the dataset download."
    ),
)
parser.add_argument(
    "--no-lidar",
    action="store_true",
    default=False,
    help="Bench2Drive: omit lidar_path/sweeps (exactly the reference infos)",
)
parser.add_argument(
    "--allow-missing-val",
    action="store_true",
    default=False,
    help="Bench2Drive: skip val clips that are not on disk instead of failing",
)
parser.add_argument(
    "--keep-empty-frames",
    action="store_true",
    default=False,
    help="Bench2Drive: keep frames where no box is visible (the reference drops them)",
)
parser.add_argument(
    "--frame-interval",
    type=int,
    default=1,
    help="Bench2Drive: keep frame_idx %% N == 0; 5 + --keep-empty-frames is Mask2Map's 2 Hz set",
)
args = parser.parse_args()

if __name__ == "__main__":
    load_augmented = None
    if args.virtual:
        if args.painted:
            load_augmented = "mvp"
        else:
            load_augmented = "pointpainting"

    if args.dataset == "nuscenes" and args.version != "v1.0-mini":
        train_version = f"{args.version}-trainval"
        nuscenes_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            version=train_version,
            dataset_name="NuScenesDataset",
            out_dir=args.out_dir,
            max_sweeps=args.max_sweeps,
            load_augmented=load_augmented,
        )
        test_version = f"{args.version}-test"
        nuscenes_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            version=test_version,
            dataset_name="NuScenesDataset",
            out_dir=args.out_dir,
            max_sweeps=args.max_sweeps,
            load_augmented=load_augmented,
        )
    elif args.dataset == "nuscenes" and args.version == "v1.0-mini":
        train_version = f"{args.version}"
        nuscenes_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            version=train_version,
            dataset_name="NuScenesDataset",
            out_dir=args.out_dir,
            max_sweeps=args.max_sweeps,
            load_augmented=load_augmented,
        )
    elif args.dataset == "bench2drive":
        if args.split_file is None:
            parser.error(
                "bench2drive requires --split-file "
                "(bench2drive_base_train_val_split.json, e.g. from "
                "Bench2DriveZoo/data/splits/)"
            )
        bench2drive_data_prep(
            root_path=args.root_path,
            out_dir=args.out_dir,
            split_file=args.split_file,
            workers=args.workers,
            with_lidar=not args.no_lidar,
            max_sweeps=args.max_sweeps,
            allow_missing_val=args.allow_missing_val,
            keep_empty=args.keep_empty_frames,
            frame_interval=args.frame_interval,
        )

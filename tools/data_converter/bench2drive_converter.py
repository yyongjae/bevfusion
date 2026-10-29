"""Bench2Drive -> BEVFusion info converter.

Produces ``b2d_infos_train.pkl`` / ``b2d_infos_val.pkl`` whose per-frame
content is *identical* to Bench2DriveZoo's reference converter
(``Bench2DriveZoo/mmcv/datasets/prepare_B2D.py``, the infos VAD / UniAD /
HiP-AD students train on): same kept frames, same keys, same values, same
dtypes. The per-frame logic below is a verbatim copy of
``prepare_B2D.preprocess`` and of the ``vis_utils.py`` visibility helpers it
calls; only file I/O, clip ordering and parallelism differ. Map infos
(``b2d_map_infos.pkl``) are *not* generated.

Two keys are added on top of the reference info:

``lidar_path``
    ``"{folder}/lidar/{frame_idx:05d}.laz"``, relative to ``data_root``.
``sweeps``
    Up to ``max_sweeps`` previous *raw* frames of the same clip, most recent
    first (f-1, f-2, ...), taken regardless of whether those frames are kept
    as samples. The list stops at the clip start or at the first previous
    frame whose ``lidar/*.laz`` or ``anno/*.json.gz`` is missing. Entry::

        data_path                 relative .laz path
        frame_idx                 int
        time_lag                  (frame_idx_cur - frame_idx_prev) / 10 [s]
        sensor2lidar_rotation     (3, 3) float64
        sensor2lidar_translation  (3,)   float64

    ``sensor2lidar`` maps a point expressed in the *previous* frame's info
    lidar frame into the *current* frame's info lidar frame:
    ``world2lidar_cur @ inv(world2lidar_prev)``, with ``world2lidar`` built
    exactly as the reference does (``sensors.LIDAR_TOP.world2lidar``).

Frame interval: 0.1 s (10 Hz). The anno json has no time field; the
collector (``Bench2Drive/tools/data_collect.py``: ``Env_Manager.frame_rate =
10.0``) saves one frame per 0.1 s of simulation, which is also what the
reference's walker-speed estimate ``|dp| * 10`` assumes. Verified on real
clips: ego displacement between consecutive frames / ego speed has median
0.1004 s.

Coordinate frames
-----------------
Raw ``lidar/NNNNN.laz`` (written by ``data_collect.py``) holds points in the
CARLA *left-handed ego* frame: x forward, y right, z up, origin at the ego
actor on the ground (the collector adds the mount offset [-0.39, 0, 1.84] to
the sensor-frame points; no rotation). The LAS intensity field is all zeros.

The info "lidar" frame (``sensors.LIDAR_TOP``; ``gt_boxes`` live in it) is
right-handed: x right, y forward, z up, origin at LIDAR_TOP (1.84 m above
the ground, 0.39 m behind the ego origin). ``lidar2ego`` is
``[[0,1,0,-0.39],[-1,0,0,0],[0,0,1,1.84]]`` mapping into the right-handed
ego frame (x forward, y left, z up). Hence the loader must convert raw
points with ``p_L = inv(lidar2ego) @ [x, -y, z, 1]``, i.e.
``(x, y, z) -> (y, x + 0.39, z - 1.84)``. The converter only stores the
lidar->lidar sweep transforms; it never reads point clouds.

Split / ordering
----------------
val   = ``train_val_split["val"]`` in file order (as the reference).
train = every ``v1/*Town*Route*Weather*`` folder not in val, *sorted*. The
        reference uses raw ``os.listdir`` order, which is filesystem
        dependent; per-frame content is unaffected, only the clip order of
        the concatenated list can differ. Within a clip frames are in
        ascending frame index, as in the reference.

Usage (from the repo root)::

    python tools/create_data.py bench2drive \\
        --root-path /path/to/bench2drive \\
        --out-dir /path/to/bench2drive/infos \\
        --split-file /path/to/bench2drive_base_train_val_split.json \\
        --workers 16 --max-sweeps 10

Expected layout::

    {data_root}/v1/<Scenario>_<TownXX>_Route<N>_Weather<M>/
        anno/00000.json.gz ...
        camera/rgb_front/00000.jpg ...      (6 rgb_* cameras)
        camera/depth_front/00000.png ...    (6 depth_* cameras, visibility filter)
        expert_assessment/-0001.npz 00000.npz ...
        lidar/00000.laz ...
"""

import argparse
import gzip
import json
import multiprocessing
import os
import pickle
import time
from os.path import join

import cv2
import numpy as np
from pyquaternion import Quaternion
from tqdm import tqdm

# --------------------------------------------------------------------------- #
# Constants (verbatim from prepare_B2D.py)
# --------------------------------------------------------------------------- #

MAX_DISTANCE = 75              # Filter bounding boxes that are too far from the vehicle
FILTER_Z_SHRESHOLD = 10        # Filter bounding boxes that are too high/low from the vehicle
FILTER_INVISINLE = True        # Filter bounding boxes based on visibility
NUM_VISIBLE_SHRESHOLD = 1      # Filter bounding boxes with fewer visible vertices than this value
NUM_OUTPOINT_SHRESHOLD = 7     # Filter bounding boxes where the number of vertices outside the frame is greater than this value in all cameras
CAMERAS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
CAMERA_TO_FOLDER_MAP = {'CAM_FRONT':'rgb_front', 'CAM_FRONT_LEFT':'rgb_front_left', 'CAM_FRONT_RIGHT':'rgb_front_right', 'CAM_BACK':'rgb_back', 'CAM_BACK_LEFT':'rgb_back_left', 'CAM_BACK_RIGHT':'rgb_back_right'}

stand_to_ue4_rotate = np.array([[ 0, 0, 1, 0],
                                [ 1, 0, 0, 0],
                                [ 0,-1, 0, 0],
                                [ 0, 0, 0, 1]])

lidar_to_righthand_ego = np.array([[  0, 1, 0, 0],
                                   [ -1, 0, 0, 0],
                                   [  0, 0, 1, 0],
                                   [  0, 0, 0, 1]])

lefthand_ego_to_lidar = np.array([[ 0, 1, 0, 0],
                                  [ 1, 0, 0, 0],
                                  [ 0, 0, 1, 0],
                                  [ 0, 0, 0, 1]])

left2right = np.eye(4)
left2right[1,1] = -1

# Bench2Drive frames are saved at 10 Hz (see module docstring).
FRAME_RATE = 10.0

# --------------------------------------------------------------------------- #
# Visibility helpers (verbatim from Bench2DriveZoo/mmcv/datasets/vis_utils.py;
# that module imports open3d, so the functions are copied instead of imported)
# --------------------------------------------------------------------------- #

WINDOW_HEIGHT = 900
WINDOW_WIDTH = 1600


def point_is_occluded(point, vertex_depth, depth_map):
    """ Checks whether or not the four pixels directly around the given point has less depth than the given vertex depth
        If True, this means that the point is occluded.
    """
    y, x = map(int, point)
    from itertools import product
    neigbours = product((1, -1), repeat=2)
    is_occluded = []
    for dy, dx in neigbours:
        if point_in_canvas_hw((dy+y, dx+x)):
            # If the depth map says the pixel is closer to the camera than the actual vertex
            if depth_map[y+dy, x+dx] < vertex_depth:
                is_occluded.append(True)
            else:
                is_occluded.append(False)
    # Only say point is occluded if all four neighbours are closer to camera than vertex
    return all(is_occluded)


def calculate_occlusion_stats(bbox_points, depth, depth_map, max_render_depth):
    """ Draws each vertex in vertices_pos2d if it is in front of the camera
        The color is based on whether the object is occluded or not.
        Returns the number of visible vertices and the number of vertices outside the camera.
    """
    num_visible_vertices = 0
    num_invisible_vertices = 0
    num_vertices_outside_camera = 0
    points = []

    for i in range(len(bbox_points)):
        x_2d = bbox_points[i][0]
        y_2d = bbox_points[i][1]
        point_depth = depth[i]

        # if the point is in front of the camera but not too far away
        if max_render_depth > point_depth > 0 and point_in_canvas_hw((y_2d, x_2d)):
            #is_occluded_v = point_is_occluded_vectorized([[y_2d, x_2d]], point_depth, depth_map)
            is_occluded = point_is_occluded(
                (y_2d, x_2d), point_depth, depth_map)

            if is_occluded:
                vertex_color = (0,0,255) # bgr, red
                num_invisible_vertices += 1
            else:
                num_visible_vertices += 1
                vertex_color = (0,255,0) # bgr, green
            points.append((x_2d, y_2d, vertex_color))
        else:
            num_vertices_outside_camera += 1
    return num_visible_vertices, num_invisible_vertices, num_vertices_outside_camera, points


def point_in_canvas_hw(pos):
    """Return true if point is in canvas"""
    if (pos[0] >= 0) and (pos[0] < WINDOW_HEIGHT) and (pos[1] >= 0) and (pos[1] < WINDOW_WIDTH):
        return True
    return False


def calculate_cube_vertices(center, extent):
    cx, cy, cz = center
    x, y, z = extent
    vertices = [
        (cx + x, cy + y, cz + z),
        (cx + x, cy + y, cz - z),
        (cx + x, cy - y, cz + z),
        (cx + x, cy - y, cz - z),
        (cx - x, cy + y, cz + z),
        (cx - x, cy + y, cz - z),
        (cx - x, cy - y, cz + z),
        (cx - x, cy - y, cz - z)
    ]
    return vertices


# --------------------------------------------------------------------------- #
# Geometry helpers (verbatim from prepare_B2D.py)
# --------------------------------------------------------------------------- #

def apply_trans(vec,world2ego):
    vec = np.concatenate((vec,np.array([1])))
    t = world2ego @ vec
    return t[0:3]


def get_npc2world(npc):
    for key in ['world2vehicle','world2ego','world2sign','world2ped']:
        if key in npc.keys():
            npc2world = np.linalg.inv(np.array(npc[key]))
            yaw_from_matrix = np.arctan2(npc2world[1,0], npc2world[0,0])
            yaw = npc['rotation'][-1] / 180 * np.pi
            if abs(yaw-yaw_from_matrix)> 0.01:
                npc2world[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=yaw).rotation_matrix
            npc2world = left2right @ npc2world @ left2right
            return npc2world
    npc2world = np.eye(4)
    npc2world[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=npc['rotation'][-1]/180*np.pi).rotation_matrix
    npc2world[0:3,3] = np.array(npc['location'])
    return left2right @ npc2world @ left2right


def get_image_point(loc, K, w2c):
    point = np.array([loc[0], loc[1], loc[2], 1])
    point_camera = np.dot(w2c, point)
    point_camera = point_camera[0:3]
    depth = point_camera[2]
    point_img = np.dot(K, point_camera)
    point_img[0] /= point_img[2]
    point_img[1] /= point_img[2]
    return point_img[0:2], depth


def get_action(index):
    Discrete_Actions_DICT = {
        0:  (0, 0, 1, False),
        1:  (0.7, -0.5, 0, False),
        2:  (0.7, -0.3, 0, False),
        3:  (0.7, -0.2, 0, False),
        4:  (0.7, -0.1, 0, False),
        5:  (0.7, 0, 0, False),
        6:  (0.7, 0.1, 0, False),
        7:  (0.7, 0.2, 0, False),
        8:  (0.7, 0.3, 0, False),
        9:  (0.7, 0.5, 0, False),
        10: (0.3, -0.7, 0, False),
        11: (0.3, -0.5, 0, False),
        12: (0.3, -0.3, 0, False),
        13: (0.3, -0.2, 0, False),
        14: (0.3, -0.1, 0, False),
        15: (0.3, 0, 0, False),
        16: (0.3, 0.1, 0, False),
        17: (0.3, 0.2, 0, False),
        18: (0.3, 0.3, 0, False),
        19: (0.3, 0.5, 0, False),
        20: (0.3, 0.7, 0, False),
        21: (0, -1, 0, False),
        22: (0, -0.6, 0, False),
        23: (0, -0.3, 0, False),
        24: (0, -0.1, 0, False),
        25: (1, 0, 0, False),
        26: (0, 0.1, 0, False),
        27: (0, 0.3, 0, False),
        28: (0, 0.6, 0, False),
        29: (0, 1.0, 0, False),
        30: (0.5, -0.5, 0, True),
        31: (0.5, -0.3, 0, True),
        32: (0.5, -0.2, 0, True),
        33: (0.5, -0.1, 0, True),
        34: (0.5, 0, 0, True),
        35: (0.5, 0.1, 0, True),
        36: (0.5, 0.2, 0, True),
        37: (0.5, 0.3, 0, True),
        38: (0.5, 0.5, 0, True),
        }
    throttle, steer, brake, reverse = Discrete_Actions_DICT[index]
    return throttle, steer, brake


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #

def _read_gray_depth(path):
    """Return what the reference uses: ``cv2.imread(path)[:, :, 0]``.

    Raises instead of silently substituting zeros when the PNG is missing or
    unreadable. Bench2Drive depth PNGs are 8-bit grayscale, for which
    IMREAD_UNCHANGED returns exactly the channel IMREAD_COLOR would replicate
    (and ~40% faster); anything else goes through the reference call.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError('Bench2Drive depth image missing: ' + path)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None and img.ndim == 2 and img.dtype == np.uint8:
        return img
    img = cv2.imread(path)
    if img is None:
        raise IOError('Bench2Drive depth image unreadable: ' + path)
    return img[:, :, 0]


class _LazyDepth(dict):
    """Per-frame camera -> gray depth map, decoded on first access.

    The reference decodes all six depth PNGs of every frame up front; the
    visibility filter stops at the first camera that sees a box, so most
    frames never touch some cameras. Values are identical; existence of all
    six files is still checked eagerly (``__init__``).
    """

    def __init__(self, paths):
        super().__init__()
        for cam, path in paths.items():
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    'Bench2Drive depth image missing: ' + path)
        self._paths = paths

    def __missing__(self, cam):
        value = _read_gray_depth(self._paths[cam])
        self[cam] = value
        return value


def lidar_rel_path(folder_name, frame_idx):
    return join(folder_name, 'lidar', '{:05d}.laz'.format(frame_idx))


# --------------------------------------------------------------------------- #
# Per-clip conversion
# --------------------------------------------------------------------------- #

def convert_clip(data_root, folder_name, with_lidar=True, max_sweeps=10, keep_empty=False, frame_interval=1):
    """Convert one clip (``folder_name`` = ``'v1/<clip>'``) to info dicts.

    The body of the frame loop is ``prepare_B2D.preprocess`` verbatim
    (variable names kept so it can be diffed), plus the two extra keys.
    """
    cameras = CAMERAS
    final_data = []

    folder_path = join(data_root, folder_name)
    ann_names = sorted(os.listdir(join(folder_path,'anno')),key= lambda x: int(x.split('.')[0]))
    if with_lidar:
        lidar_dir = join(folder_path, 'lidar')
        lidar_files = set(os.listdir(lidar_dir)) if os.path.isdir(lidar_dir) else set()
    # world2lidar of every raw frame seen so far (kept or not), for sweeps.
    raw_world2lidar = {}

    last_position_dict = {}
    for ann_name in ann_names:
        position_dict = {}
        frame_data = {}
        with gzip.open(join(folder_path,'anno',ann_name), 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
        frame_data['folder'] = folder_name
        frame_data['town_name'] =  folder_name.split('/')[1].split('_')[1]
        frame_data['command_far_xy'] = np.array([anno['x_command_far'],-anno['y_command_far']])
        frame_data['command_far'] = anno['command_far']
        frame_data['command_near_xy'] = np.array([anno['x_command_near'],-anno['y_command_near']])
        frame_data['command_near'] = anno['command_near']
        frame_data['frame_idx'] = int(ann_name.split('.')[0])
        frame_data['ego_yaw'] = -np.nan_to_num(anno['theta'],nan=np.pi)+np.pi/2
        frame_data['ego_translation'] = np.array([anno['x'],-anno['y'],0])
        frame_data['ego_vel'] = np.array([anno['speed'],0,0])
        frame_data['ego_accel'] = np.array([anno['acceleration'][0],-anno['acceleration'][1],anno['acceleration'][2]])
        frame_data['ego_rotation_rate'] = -np.array(anno['angular_velocity'])
        frame_data['ego_size'] = np.array([anno['bounding_boxes'][0]['extent'][1],anno['bounding_boxes'][0]['extent'][0],anno['bounding_boxes'][0]['extent'][2]])*2
        world2ego = left2right @ anno['bounding_boxes'][0]['world2ego'] @ left2right
        frame_data['world2ego'] = world2ego
        if frame_data['frame_idx'] == 0:
            expert_file_path = join(folder_path,'expert_assessment','-0001.npz')
        else:
            expert_file_path = join(folder_path,'expert_assessment',str(frame_data['frame_idx']-1).zfill(5)+'.npz')
        expert_data = np.load(expert_file_path,allow_pickle=True)['arr_0']
        action_id = expert_data[-1]
        throttle, steer, brake = get_action(action_id)
        frame_data['brake'] = brake
        frame_data['throttle'] = throttle
        frame_data['steer'] = steer
        ###get sensor infos###
        sensor_infos = {}
        depth_paths = {}
        for cam in CAMERAS:
            sensor_infos[cam] = {}
            sensor_infos[cam]['cam2ego'] = left2right @ np.array(anno['sensors'][cam]['cam2ego']) @ stand_to_ue4_rotate
            sensor_infos[cam]['intrinsic'] = np.array(anno['sensors'][cam]['intrinsic'])
            sensor_infos[cam]['world2cam'] = np.linalg.inv(stand_to_ue4_rotate) @ np.array(anno['sensors'][cam]['world2cam']) @left2right
            sensor_infos[cam]['data_path'] = join(folder_name,'camera',CAMERA_TO_FOLDER_MAP[cam],ann_name.split('.')[0]+'.jpg')
            depth_paths[cam] = join(data_root,sensor_infos[cam]['data_path']).replace('rgb_','depth_').replace('.jpg','.png')
        cam_gray_depth = _LazyDepth(depth_paths)
        sensor_infos['LIDAR_TOP'] = {}
        sensor_infos['LIDAR_TOP']['lidar2ego'] = left2right @ np.array(anno['sensors']['LIDAR_TOP']['lidar2ego']) @ left2right @ lidar_to_righthand_ego
        world2lidar = lefthand_ego_to_lidar @ np.array(anno['sensors']['LIDAR_TOP']['world2lidar']) @ left2right
        sensor_infos['LIDAR_TOP']['world2lidar'] = world2lidar
        frame_data['sensors'] = sensor_infos
        raw_world2lidar[frame_data['frame_idx']] = world2lidar
        ###get bounding_boxes infos###
        gt_boxes = []
        gt_names = []
        gt_ids = []
        num_points_list = []
        npc2world_list = []
        for npc in anno['bounding_boxes']:
            if npc['class'] == 'ego_vehicle': continue
            if npc['distance'] > MAX_DISTANCE: continue
            if abs(npc['location'][2] - anno['bounding_boxes'][0]['location'][2]) > FILTER_Z_SHRESHOLD: continue
            center = np.array([npc['center'][0],-npc['center'][1],npc['center'][2]]) # left hand -> right hand
            extent = np.array([npc['extent'][1],npc['extent'][0],npc['extent'][2]])  # lwh -> wlh
            position_dict[npc['id']] = center
            local_center = apply_trans(center, world2lidar)
            size = extent * 2
            if 'world2vehicle' in npc.keys():
                world2vehicle = left2right @ np.array(npc['world2vehicle'])@left2right
                vehicle2lidar = world2lidar @ np.linalg.inv(world2vehicle)
                yaw_local = np.arctan2(vehicle2lidar[1,0], vehicle2lidar[0,0])

            else:
                yaw_local = -npc['rotation'][-1]/180*np.pi - frame_data['ego_yaw'] +np.pi / 2
            yaw_local_in_lidar_box = -yaw_local - np.pi / 2
            while yaw_local < -np.pi:
                yaw_local += 2*np.pi
            while yaw_local > np.pi:
                yaw_local -= 2*np.pi
            if 'speed' in npc.keys():
                if 'vehicle' in npc['class']:  # only vehicles have correct speed
                    speed = npc['speed']
                else:
                    # NOTE (kept from the reference on purpose): the last
                    # position is that of the last *kept* frame, so across
                    # dropped frames this over-estimates the speed. Students
                    # trained on reference infos see the same GT.
                    if npc['id'] in last_position_dict.keys():  #calculate speed for other object
                        speed = np.linalg.norm((center-last_position_dict[npc['id']])[0:2]) * 10
                    else:
                        speed = 0
            else:
                speed = 0
            if 'num_points' in npc.keys():
                num_points = npc['num_points']
            else:
                num_points = -1
            npc2world = get_npc2world(npc)
            speed_x = speed * np.cos(yaw_local)
            speed_y = speed * np.sin(yaw_local)

            ###fliter_bounding_boxes###
            if FILTER_INVISINLE:
                valid = False
                box2lidar = np.eye(4)
                box2lidar[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=yaw_local).rotation_matrix
                box2lidar[0:3,3] = local_center
                lidar2box = np.linalg.inv(box2lidar)
                raw_verts = calculate_cube_vertices(local_center,extent)
                verts = []
                for raw_vert in raw_verts:
                    tmp = np.dot(lidar2box, [raw_vert[0], raw_vert[1], raw_vert[2],1])
                    tmp[0:3] += local_center
                    verts.append(tmp.tolist()[:-1])
                for cam in cameras:
                    lidar2cam = np.linalg.inv(frame_data['sensors'][cam]['cam2ego']) @ sensor_infos['LIDAR_TOP']['lidar2ego']
                    test_points = []
                    test_depth = []
                    for vert in verts:
                        point, depth = get_image_point(vert, frame_data['sensors'][cam]['intrinsic'], lidar2cam)
                        if depth > 0:
                            test_points.append(point)
                            test_depth.append(depth)

                    num_visible_vertices, num_invisible_vertices, num_vertices_outside_camera, colored_points = calculate_occlusion_stats(np.array(test_points), np.array(test_depth),  cam_gray_depth[cam], max_render_depth=MAX_DISTANCE)
                    if num_visible_vertices>NUM_VISIBLE_SHRESHOLD and num_vertices_outside_camera<NUM_OUTPOINT_SHRESHOLD:
                        valid = True
                        break
            else:
                valid = True
            if valid:
                npc2world_list.append(npc2world)
                num_points_list.append(num_points)
                gt_boxes.append(np.concatenate([local_center,size,np.array([yaw_local_in_lidar_box,speed_x,speed_y])]))
                gt_names.append(npc['type_id'])
                gt_ids.append(int(npc['id']))

        if len(gt_boxes) == 0:
            if not keep_empty:
                continue
            # Kept with no boxes (Mask2Map's frame set has these). Like a
            # dropped frame it does not move last_position_dict, so every
            # other frame stays identical to the reference.
            gt_ids = np.zeros(0, dtype=np.int64)
            gt_names = np.zeros(0, dtype='<U1')
            num_points_list = np.zeros(0, dtype=np.int64)
            gt_boxes = np.zeros((0, 9))
            npc2world = np.zeros((0, 4, 4))
        else:
            last_position_dict = position_dict.copy()
            gt_ids = np.array(gt_ids)
            gt_names = np.array(gt_names)
            num_points_list = np.array(num_points_list)
            gt_boxes = np.stack(gt_boxes)
            npc2world = np.stack(npc2world_list)
        frame_data['gt_ids'] = gt_ids
        frame_data['gt_boxes'] = gt_boxes
        frame_data['gt_names'] = gt_names
        frame_data['num_points'] = num_points_list
        frame_data['npc2world'] = npc2world
        # ---- additions (not in the reference) ----
        if with_lidar:
            frame_idx = frame_data['frame_idx']
            name = '{:05d}.laz'.format(frame_idx)
            if name not in lidar_files:
                raise FileNotFoundError('Bench2Drive LiDAR missing: ' + join(data_root, lidar_rel_path(folder_name, frame_idx)))
            frame_data['lidar_path'] = lidar_rel_path(folder_name, frame_idx)
            frame_data['sweeps'] = _collect_sweeps(folder_name, frame_idx, world2lidar, raw_world2lidar, lidar_files, max_sweeps)
        final_data.append(frame_data)
    # Subsample only after the whole clip is converted: walker speeds come
    # from the previous converted frame, so dropping frames earlier would
    # change them.
    return [f for f in final_data if f['frame_idx'] % frame_interval == 0]


def _collect_sweeps(folder_name, frame_idx, world2lidar_cur, raw_world2lidar, lidar_files, max_sweeps):
    """Previous raw frames f-1, f-2, ... (most recent first).

    ``raw_world2lidar`` holds every annotated raw frame processed so far
    (frames are processed in ascending order), so a missing key means the
    anno json of that frame does not exist.
    """
    sweeps = []
    for prev_idx in range(frame_idx - 1, frame_idx - 1 - max_sweeps, -1):
        if prev_idx < 0:
            break
        if prev_idx not in raw_world2lidar:
            break
        if '{:05d}.laz'.format(prev_idx) not in lidar_files:
            break
        sensor2lidar = world2lidar_cur @ np.linalg.inv(raw_world2lidar[prev_idx])
        sweeps.append(dict(
            data_path=lidar_rel_path(folder_name, prev_idx),
            frame_idx=prev_idx,
            time_lag=(frame_idx - prev_idx) / FRAME_RATE,
            sensor2lidar_rotation=sensor2lidar[0:3, 0:3].copy(),
            sensor2lidar_translation=sensor2lidar[0:3, 3].copy(),
        ))
    return sweeps


# --------------------------------------------------------------------------- #
# Parallel driver
# --------------------------------------------------------------------------- #

def _worker_init():
    # Tiny 4x4 matmuls/inverses: multi-threaded BLAS only adds contention
    # when many worker processes run side by side.
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    cv2.setNumThreads(1)


def _convert_clip_job(job):
    data_root, folder_name, with_lidar, max_sweeps, keep_empty, frame_interval = job
    try:
        return convert_clip(data_root, folder_name, with_lidar, max_sweeps, keep_empty, frame_interval)
    except Exception as e:
        raise RuntimeError('Bench2Drive conversion failed for {}: {!r}'.format(folder_name, e)) from e


def generate_infos(folder_list, split_name, data_root, out_dir, workers=4, with_lidar=True, max_sweeps=10,
                   keep_empty=False, frame_interval=1):
    """Convert ``folder_list`` (in order) and write ``b2d_infos_<split>.pkl``.

    Clips are distributed over ``workers`` processes; results are gathered
    in ``folder_list`` order, so the output is deterministic.
    """
    jobs = [(data_root, folder, with_lidar, max_sweeps, keep_empty, frame_interval) for folder in folder_list]
    infos = []
    t0 = time.time()
    # Always go through a pool (also for workers=1): results then take the
    # same pickle round trip, so the output file is byte-identical for any
    # worker count.
    pool = multiprocessing.Pool(max(1, workers), initializer=_worker_init)
    try:
        for clip_infos in tqdm(pool.imap(_convert_clip_job, jobs, chunksize=1), total=len(jobs), desc=split_name):
            infos.extend(clip_infos)
    finally:
        pool.terminate()
        pool.join()
    out_path = join(out_dir, 'b2d_infos_{}.pkl'.format(split_name))
    with open(out_path, 'wb') as f:
        pickle.dump(infos, f)
    print('Saved {} {} samples from {} clips -> {} ({:.0f}s)'.format(
        len(infos), split_name, len(folder_list), out_path, time.time() - t0))
    return infos


def get_split_folders(data_root, split_file, allow_missing_val=False):
    """Return (train_list, val_list) of ``'v1/<clip>'`` folder names."""
    if split_file is None or not os.path.isfile(split_file):
        raise FileNotFoundError(
            'Bench2Drive split file not found: {!r}. Pass --split-file, e.g. '
            'Bench2DriveZoo/data/splits/bench2drive_base_train_val_split.json'.format(split_file))
    with open(split_file, 'r') as f:
        train_val_split = json.load(f)
    val_list = list(train_val_split['val'])
    # Reference: os.listdir order (filesystem dependent) -> sorted here.
    # Non-directories (e.g. a stray archive) are skipped; the reference
    # would crash on them.
    all_folder = sorted(os.listdir(join(data_root, 'v1')))
    train_list = []
    for foldername in all_folder:
        if 'Town' in foldername and 'Route' in foldername and 'Weather' in foldername and not join('v1',foldername) in train_val_split['val']:
            if os.path.isdir(join(data_root, 'v1', foldername)):
                train_list.append(join('v1',foldername))
    missing = [v for v in val_list if not os.path.isdir(join(data_root, v, 'anno'))]
    if missing:
        msg = '{} of {} val clips missing under {} (e.g. {})'.format(
            len(missing), len(val_list), data_root, missing[:3])
        if not allow_missing_val:
            raise FileNotFoundError(msg + '; pass --allow-missing-val to convert only the present ones')
        print('WARNING: ' + msg + '; skipping them')
        val_list = [v for v in val_list if v not in missing]
    return train_list, val_list


def create_bench2drive_infos(data_root, out_dir, split_file, workers=4, with_lidar=True, max_sweeps=10, allow_missing_val=False,
                             keep_empty=False, frame_interval=1):
    """Generate ``b2d_infos_train.pkl`` and ``b2d_infos_val.pkl`` in ``out_dir``.

    Args:
        data_root (str): Bench2Drive root (contains ``v1/``).
        out_dir (str): Output directory.
        split_file (str): ``bench2drive_base_train_val_split.json`` (``val`` key).
        workers (int): Worker processes (clips are converted in parallel).
        with_lidar (bool): Add ``lidar_path`` / ``sweeps``. False gives
            exactly the reference infos.
        max_sweeps (int): Max previous frames per sample in ``sweeps``.
        allow_missing_val (bool): Skip val clips that are not on disk
            instead of failing.
        keep_empty (bool): Keep frames in which no box passes the
            visibility filter (with empty GT) instead of dropping them as
            the reference does. The other frames are unchanged.
        frame_interval (int): Keep only frames with ``frame_idx %
            frame_interval == 0``. 5 with ``keep_empty`` gives Mask2Map-B2D's
            2 Hz set (its tools/b2d/create_b2d_infos.py).
    """
    train_list, val_list = get_split_folders(data_root, split_file, allow_missing_val)
    os.makedirs(out_dir, exist_ok=True)
    print('Bench2Drive: {} train clips, {} val clips'.format(len(train_list), len(val_list)))
    generate_infos(train_list, 'train', data_root, out_dir, workers, with_lidar, max_sweeps, keep_empty, frame_interval)
    generate_infos(val_list, 'val', data_root, out_dir, workers, with_lidar, max_sweeps, keep_empty, frame_interval)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Bench2Drive info converter for BEVFusion')
    parser.add_argument('--data-root', required=True, help='Bench2Drive root (contains v1/)')
    parser.add_argument('--out-dir', required=True, help='output directory for b2d_infos_*.pkl')
    parser.add_argument('--split-file', required=True, help='bench2drive_base_train_val_split.json')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-sweeps', type=int, default=10)
    parser.add_argument('--no-lidar', action='store_true', help='omit lidar_path/sweeps (pure reference infos)')
    parser.add_argument('--allow-missing-val', action='store_true')
    parser.add_argument('--keep-empty-frames', action='store_true', help='keep frames with no visible box')
    parser.add_argument('--frame-interval', type=int, default=1, help='keep frame_idx %% N == 0 (5: 2 Hz)')
    args = parser.parse_args()
    create_bench2drive_infos(args.data_root, args.out_dir, args.split_file, args.workers,
                             not args.no_lidar, args.max_sweeps, args.allow_missing_val,
                             args.keep_empty_frames, args.frame_interval)

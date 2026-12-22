"""从录制的 RealSense 左右红外和 RGB 图像重建全局彩色点云，长度单位为毫米。"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Recon.Aruco_pose import Aruco_pose_Estimater
from Recon.Charuco_pose import CharucoPoseEstimator
from Recon.config_loader import load_config
from jiegouguang.color import project_depth_to_rgb
from jiemian.cameras.realsense_gray_camera import modified_brown_maps
from jiemian.cameras.realsense_stereo_camera import (
    STEREO_METHODS,
    default_checkpoint,
    infer_scaled,
    stereo_geometry,
)

REGISTRATION_METHODS = {'none': None, 'ejrgf': 'ejrgf', 'graph': 'pose_graph'}
REGISTRATION_INPUTS_DIR = 'registration_inputs'
INITIAL_POSES_FILE = 'initial_poses.json'


@dataclass
class FrameObservation:
    name: str
    frame_index: int
    aruco_count: int
    poses: dict


class OfflineJointCalibration:
    def minimum_markers_for_joint_calibration(self, board_id):
        # 相邻板在同一视角下往往只有部分标记可见。
        return min(2, len(self.board_marker_layouts[board_id]))


class OfflineCharucoEstimator(OfflineJointCalibration, CharucoPoseEstimator):
    pass


class OfflineArucoEstimator(OfflineJointCalibration, Aruco_pose_Estimater):
    pass


def frame_names(data_dir):
    streams = {
        stream: {path.name for path in (data_dir / stream).glob('*.png')
                 if path.is_file() and re.fullmatch(r'[0-9]{6}\.png', path.name)}
        for stream in ('left', 'right', 'rgb')
    }
    rgb_names = streams['rgb']
    if not rgb_names:
        raise ValueError(f'{data_dir} 中没有带录制序号的 RGB 图像')
    stereo_names = streams['left'] & streams['right'] & rgb_names
    incomplete = rgb_names - stereo_names
    if incomplete:
        print(f'{len(incomplete)} 帧 RGB 缺少配对红外图像，仅用于板间标定', flush=True)
    # 避免使用 frames.jsonl 中已删除的记录。
    return sorted(rgb_names), stereo_names


def read_image(path, flags, size):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f'图像读取失败：{path}')
    if image.shape[:2] != size[::-1]:
        raise ValueError(f'{path} 的图像尺寸与标定尺寸 {size} 不匹配')
    return image


class RecordingCalibration:
    def __init__(self, path):
        calibration = json.loads(path.read_text(encoding='utf-8'))
        intrinsics = calibration['intrinsics']
        rgb = intrinsics['rgb']
        self.rgb_k = np.asarray(rgb['camera_matrix'], dtype=np.float64)
        self.rgb_size = (rgb['width'], rgb['height'])
        self.rgb_maps = None
        distortion = np.asarray(rgb['distortion_coefficients'], dtype=np.float64)
        model = rgb['distortion_model'].rsplit('.', 1)[-1]
        if np.any(distortion):
            if model in ('modified_brown_conrady', 'inverse_brown_conrady'):
                self.rgb_maps = modified_brown_maps(self.rgb_k, distortion, *self.rgb_size)
            elif model == 'brown_conrady':
                self.rgb_maps = cv2.initUndistortRectifyMap(
                    self.rgb_k, distortion, None, self.rgb_k, self.rgb_size, cv2.CV_32FC1)
            else:
                raise ValueError(f'不支持的 RGB 畸变模型：{model}')

        left, right = (intrinsics[stream] for stream in ('left_ir', 'right_ir'))
        self.ir_size = (left['width'], left['height'])
        if self.ir_size != (right['width'], right['height']):
            raise ValueError('左右红外流的标定尺寸须一致')
        ir_parameters = []
        for stream in (left, right):
            coefficients = np.asarray(stream['distortion_coefficients'], dtype=np.float64)
            if np.any(coefficients) and stream['distortion_model'].rsplit('.', 1)[-1] != 'brown_conrady':
                raise ValueError(f"不支持的红外畸变模型：{stream['distortion_model']}")
            ir_parameters.append((np.asarray(stream['camera_matrix'], dtype=np.float64), coefficients))
        stereo = calibration['extrinsics']['left_ir_to_right_ir']
        self.ir_maps, self.ir_k, self.baseline_m, rectification = stereo_geometry(
            *ir_parameters, np.asarray(stereo['rotation'], dtype=np.float64),
            stereo['translation_m'], self.ir_size, return_rotation=True)
        ir_to_rgb = calibration['extrinsics']['left_ir_to_rgb']
        # 校正后的左目 -> 原始左目 -> RGB。将录制外参的平移转换为毫米。
        self.rectified_to_rgb = np.asarray(ir_to_rgb['rotation'], dtype=np.float64) @ rectification.T
        self.rgb_translation_mm = np.asarray(ir_to_rgb['translation_m'], dtype=np.float64) * 1000.0

    def read_rgb(self, path):
        image = read_image(path, cv2.IMREAD_COLOR, self.rgb_size)
        if self.rgb_maps is not None:
            image = cv2.remap(image, *self.rgb_maps, cv2.INTER_LINEAR)
        return image


def register_boards(estimator, observations, max_joint_views):
    first = next((poses for poses in observations if poses), None)
    if first is None:
        raise ValueError('通过 ArUco 数量筛选的帧中没有可定位的标定板')
    anchor = estimator.choose_best_marker_pose(first)
    estimator.anchor_marker_id = anchor
    estimator.marker_to_anchor_transforms[anchor] = np.eye(4)
    failed_pairs = set()
    while True:
        estimator.board_calibration_frames = {}
        for poses in observations:
            estimator.collect_joint_calibration_frames(poses)
        links = sorted(estimator.board_calibration_frames.items(),
                       key=lambda item: (-len(item[1]), item[0]))
        for pair, views in links:
            if pair in failed_pairs or len(views) < estimator.MIN_JOINT_CALIBRATION_FRAMES:
                continue
            # 从整个重叠区间均匀取视角，控制联合重投影优化的规模。
            indices = np.linspace(0, len(views) - 1, min(len(views), max_joint_views), dtype=int)
            estimator.board_calibration_frames = {pair: [views[index] for index in indices]}
            if estimator.jointly_calibrate_board(pair[1]):
                break
            failed_pairs.add(pair)
        else:
            return


def make_board_estimator(calibration, board_config, pose_mode='charuco'):
    if pose_mode == 'charuco':
        return OfflineCharucoEstimator.from_board_config(
            calibration.rgb_k, np.zeros(5), calibration.rgb_size, board_config)

    config = yaml.safe_load(board_config.read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError(f'{board_config} 须提供板配置映射')
    if 'defaults' in config:
        config = load_config(board_config)
    marker_length = float(config.get('aruco_length', 0))
    if not np.isfinite(marker_length) or marker_length <= 0:
        raise ValueError(f'{board_config} 须提供正的 aruco_length（毫米）')
    dictionary_name = (config.get('charuco') or {}).get('dictionary', 'DICT_6X6_1000')
    dictionary = getattr(cv2.aruco, dictionary_name)
    return OfflineArucoEstimator(
        calibration.rgb_k, np.zeros(5), marker_length, image_size=calibration.rgb_size,
        aruco_dict=dictionary, board_marker_layouts=config['boards'])


def scan_board_observations(data_dir, names, calibration, estimator, aruco_count_threshold):
    board_marker_ids = set().union(*estimator.board_marker_layouts.values())
    observations = []
    for index, name in enumerate(names, 1):
        image = calibration.read_rgb(data_dir / 'rgb' / name)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, ids, detected = estimator.estimate_marker_poses(gray)
        marker_count = len(board_marker_ids.intersection(ids.ravel())) if ids is not None else 0
        if marker_count > aruco_count_threshold:
            poses = {
                board_id: pose for board_id, pose in detected.items()
                if pose['reprojection_error_mean'] <= estimator.MAX_JOINT_CALIBRATION_RMSE_PX
                and pose['tvec_obj_to_cam'][2, 0] > 0
            }
            observations.append(FrameObservation(name, int(Path(name).stem), marker_count, poses))
        if index % 100 == 0 or index == len(names):
            print(f'已识别 {index}/{len(names)} 帧，{len(observations)} 帧的 ArUco 数量超过 '
                  f'{aruco_count_threshold}', flush=True)
    return observations


def select_keyframes(observations, stereo_names, registered_boards, min_gap):
    keyframes = []
    for frame in observations:
        if frame.name not in stereo_names or registered_boards.isdisjoint(frame.poses):
            continue
        # 用原始录制序号比较，保留检测失败或文件缺失造成的间隔。
        if not keyframes or frame.frame_index - keyframes[-1].frame_index >= min_gap:
            keyframes.append(frame)
    return keyframes


def save_keyframe_poses(data_dir, keyframes, calibration, estimator, pose_dir):
    pose_dir.mkdir(parents=True, exist_ok=True)
    transforms = estimator.marker_to_anchor_transforms
    records = []
    for frame in keyframes:
        poses = frame.poses
        image = calibration.read_rgb(data_dir / 'rgb' / frame.name)
        known = sorted(transforms.keys() & poses.keys())
        reference = estimator.choose_best_marker_pose(poses, known)
        world_from_rgb = transforms[reference] @ estimator.pose_to_marker_from_camera(poses[reference])
        visualization_pose = dict(
            poses[reference], board_poses=poses, anchor_board_id=estimator.anchor_marker_id,
            reference_board_id=reference, translation_cam_to_world=world_from_rgb[:3, 3].copy(),
            board_calibration_results=estimator.board_calibration_results,
        )
        visualization = estimator.draw_pose_visualization(image, visualization_pose, frame.frame_index)
        for pose in poses.values():
            if 'charuco_ids' in pose:
                cv2.aruco.drawDetectedCornersCharuco(visualization, pose['image_points'].reshape(-1, 1, 2),
                                                     pose['charuco_ids'], (255, 255, 0))
        write_png(pose_dir / frame.name, visualization)
        records.append(dict(
            frame_index=frame.frame_index, image=frame.name, aruco_count=frame.aruco_count,
            visible_board_ids=sorted(poses), reference_board_id=reference,
            world_from_rgb=world_from_rgb.tolist(),
        ))

    board_records = {}
    for board_id, transform in sorted(transforms.items()):
        board_records[board_id] = dict(
            world_from_board=transform.tolist(),
            joint_calibration=estimator.board_calibration_results.get(board_id),
        )
    return dict(world_anchor_board_id=estimator.anchor_marker_id, length_unit='mm',
                boards=board_records, keyframes=records)


def load_stereo_model(args):
    checkpoint = args.checkpoint or ROOT / default_checkpoint(args.stereo_method)
    if not checkpoint.is_file():
        raise FileNotFoundError(f'双目模型权重不存在：{checkpoint}')
    if args.stereo_method == 'fast_foundation_stereo':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Fast FoundationStereo 需要可用的 CUDA 设备')
        from jiegouguang.fast_FoundationStereo.fast_stereo_inference import FastStereoInference
        return FastStereoInference(str(checkpoint), valid_iters=args.valid_iters)

    from jiegouguang.FoundationStereo.stereo_inference import StereoInference
    model = StereoInference(str(checkpoint))
    model.args.low_memory = True
    return model


def write_png(path, image):
    temporary = path.with_suffix('.tmp.png')
    if not cv2.imwrite(str(temporary), image):
        raise OSError(f'图像写入失败：{path}')
    temporary.replace(path)


def save_depth_maps(args, calibration, names, depth_dir, depth_vis_dir, depth_npy_dir):
    if not names:
        return
    for directory in (depth_dir, depth_vis_dir, depth_npy_dir):
        directory.mkdir(parents=True, exist_ok=True)
    model = load_stereo_model(args)
    for index, name in enumerate(names, 1):
        left, right = [
            cv2.remap(read_image(args.data_dir / stream / name, cv2.IMREAD_GRAYSCALE,
                                 calibration.ir_size), *maps, cv2.INTER_LINEAR)
            for stream, maps in zip(('left', 'right'), calibration.ir_maps)
        ]
        result = infer_scaled(model, left, right, calibration.ir_k, calibration.baseline_m,
                              args.inference_scale, valid_iters=args.valid_iters)
        # 双目推理接口以米返回深度，转为毫米后再投影到 RGB。
        depth_left_mm = np.where(result['valid_mask'], result['depth'], 0) * 1000.0
        depth_rgb_mm = project_depth_to_rgb(
            depth_left_mm, calibration.ir_k, calibration.rectified_to_rgb,
            calibration.rgb_translation_mm, calibration.rgb_k, calibration.rgb_size)
        depth_rgb_mm[(depth_rgb_mm < args.min_depth_mm) | (depth_rgb_mm > args.max_depth_mm)] = 0
        valid = depth_rgb_mm > 0
        # 与对齐后的 RGB 图同分辨率，16 位 PNG 像素值为毫米，0 表示无有效深度。
        depth_mm = np.rint(depth_rgb_mm).astype(np.uint16)
        depth_mm[valid & (depth_mm == 0)] = 1
        write_png(depth_dir / name, depth_mm)

        scaled = (depth_rgb_mm - args.min_depth_mm) / (args.max_depth_mm - args.min_depth_mm)
        color_index = np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(color_index, cv2.COLORMAP_TURBO)
        depth_vis[~valid] = 0
        write_png(depth_vis_dir / name, depth_vis)

        npy_path = (depth_npy_dir / name).with_suffix('.npy')
        temporary = npy_path.with_suffix('.tmp.npy')
        np.save(temporary, depth_rgb_mm, allow_pickle=False)
        temporary.replace(npy_path)
        if index % 20 == 0 or index == len(names):
            print(f'已写入深度图 {index}/{len(names)}，当前帧 {name}', flush=True)


def write_cloud(path, cloud):
    import open3d as o3d

    if not o3d.io.write_point_cloud(str(path), cloud):
        raise OSError(f'点云写入失败：{path}')


def fuse_keyframes(args, calibration, records, depth_dir, cloud_dir):
    import open3d as o3d
    from Recon.Reconstruction import Reconstruction

    clouds_by_board = defaultdict(o3d.geometry.PointCloud)
    registration_frames = []
    for record in records:
        name = record['image']
        board_id = record['reference_board_id']
        depth_mm = read_image(depth_dir / name, cv2.IMREAD_UNCHANGED, calibration.rgb_size)
        if depth_mm.dtype != np.uint16 or depth_mm.ndim != 2:
            raise ValueError(f'预期 16 位单通道深度图：{depth_dir / name}')
        rgb = cv2.cvtColor(calibration.read_rgb(args.data_dir / 'rgb' / name), cv2.COLOR_BGR2RGB)
        cloud = Reconstruction.depth_to_point_cloud(depth_mm, rgb, calibration.rgb_k)
        point_count = len(cloud.points)
        if point_count:
            cloud_name = f'{Path(name).stem}.ply'
            write_cloud(cloud_dir / cloud_name, cloud)
            registration_frames.append(dict(
                frame_index=record['frame_index'], image=name, cloud=cloud_name,
                world_from_rgb=record['world_from_rgb'],
            ))
            world_from_rgb = np.asarray(record['world_from_rgb'], dtype=np.float64)
            cloud.transform(world_from_rgb)
            clouds_by_board[board_id] += cloud.voxel_down_sample(args.voxel_size_mm)
        print(f'{name} 参考板 {board_id}，有效彩色点 {point_count}', flush=True)
    if not clouds_by_board:
        raise RuntimeError('深度范围内没有可融合的彩色点')
    return clouds_by_board, registration_frames


def save_registration_inputs(args, calibration, records, depth_dir):
    inputs_dir = args.output_dir / REGISTRATION_INPUTS_DIR
    inputs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = inputs_dir / INITIAL_POSES_FILE
    with TemporaryDirectory(prefix='.prepare_', dir=inputs_dir) as scratch:
        scratch = Path(scratch)
        cloud_dir = scratch / 'clouds'
        cloud_dir.mkdir()
        clouds_by_board, frames = fuse_keyframes(args, calibration, records, depth_dir, cloud_dir)
        batch_name = 'clouds_' + scratch.name.removeprefix('.prepare_')
        for frame in frames:
            frame['cloud'] = f'{batch_name}/{frame["cloud"]}'
        inputs = dict(length_unit='mm', cloud_coordinate_frame='rgb_camera', keyframes=frames)
        staged_manifest = scratch / INITIAL_POSES_FILE
        staged_manifest.write_text(json.dumps(inputs, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                   encoding='utf-8')
        # 清单一次性切换到已写完的批次，避免独立配准读到一半更新的点云。
        cloud_dir.rename(inputs_dir / batch_name)
        staged_manifest.replace(manifest_path)
    print(f'配准输入已保存：{manifest_path}（{len(frames)} 帧，单位毫米）', flush=True)
    return clouds_by_board, inputs


def save_reconstruction_clouds(output, clouds_by_board, voxel_size_mm):
    import open3d as o3d

    def save_cloud(path, cloud):
        write_cloud(path, cloud)
        print(f'点云已保存：{path}（{len(cloud.points)} 点，单位毫米）', flush=True)

    board_dir = output / 'clouds_by_board'
    board_dir.mkdir(parents=True, exist_ok=True)
    fused = o3d.geometry.PointCloud()
    for board_id, world_cloud in sorted(clouds_by_board.items()):
        fused += world_cloud
        save_cloud(board_dir / f'board_{board_id}.ply', world_cloud.voxel_down_sample(voxel_size_mm))
    save_cloud(output / 'global_cloud.ply', fused.voxel_down_sample(voxel_size_mm))


def register_saved_clouds(args, registration_settings, inputs):
    import open3d as o3d
    from Recon.Reconstruction import Reconstruction

    method = REGISTRATION_METHODS[args.global_registration]
    output = args.output_dir
    inputs_dir = output / REGISTRATION_INPUTS_DIR
    if inputs.get('length_unit') != 'mm' or inputs.get('cloud_coordinate_frame') != 'rgb_camera':
        raise ValueError('配准输入必须是毫米单位的 RGB 相机坐标系点云')
    frames = inputs['keyframes']
    node_count = len(frames)
    if node_count < 2:
        raise RuntimeError('全局配准至少需要两帧含有效深度点的关键帧')
    if method == 'pose_graph' and not 0 <= registration_settings.get('reference_node', 0) < node_count:
        raise ValueError(f'Graph 的 reference_node 须在 0 到 {node_count - 1} 之间')

    with TemporaryDirectory(prefix='.global_registration_', dir=output) as scratch:
        registration = Reconstruction(use_aruco=True, initialize_processing=False)
        registration.prepare_outputs(scratch)
        for frame in frames:
            cloud_path = inputs_dir / frame['cloud']
            if not cloud_path.is_file():
                raise FileNotFoundError(f'缺少配准输入点云：{cloud_path}')
            initial_pose = np.asarray(frame['world_from_rgb'], dtype=np.float64)
            if initial_pose.shape != (4, 4) or not np.isfinite(initial_pose).all():
                raise ValueError(f'关键帧初始位姿无效：{frame["image"]}')
            entry = dict(idx=frame['frame_index'], initial_pose=initial_pose, cloud_path=str(cloud_path))
            if method == 'ejrgf':
                # EJRGF 使用初始位姿放到锚点坐标系后的点云。
                cloud = o3d.io.read_point_cloud(str(cloud_path))
                if not len(cloud.points):
                    raise ValueError(f'配准输入点云为空：{cloud_path}')
                world_path = Path(registration.cloud_world_dir) / cloud_path.name
                write_cloud(world_path, cloud.transform(initial_pose))
                entry['cloud_world_path'] = str(world_path)
            registration.pose_graph_entries.append(entry)
        registration_settings = dict(registration_settings, final_voxel_size_mm=args.voxel_size_mm)
        result = registration.run_global_registration(method=method, **registration_settings)
        if result is None or not result['points']:
            raise RuntimeError(f'{args.global_registration} 全局配准未生成有效点云')

        registered_path = Path(result['output_path'])
        registered = o3d.io.read_point_cloud(str(registered_path))
        if len(registered.points) != result['points']:
            raise OSError(f'配准点云读取不完整：{registered_path}')
        final_path = output / f'global_cloud_{args.global_registration}.ply'
        registered_path.replace(final_path)
        print(f'配准点云已保存：{final_path}（{result["points"]} 点，'
              f'体素大小 {args.voxel_size_mm:g} 毫米）', flush=True)


def reconstruct_clouds(args, calibration, records, depth_dir, registration_settings):
    clouds_by_board, inputs = save_registration_inputs(args, calibration, records, depth_dir)
    save_reconstruction_clouds(args.output_dir, clouds_by_board, args.voxel_size_mm)
    del clouds_by_board
    if REGISTRATION_METHODS[args.global_registration]:
        register_saved_clouds(args, registration_settings, inputs)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(max_joint_views=30, aruco_count_threshold=20)
    min_keyframe_gap = 20
    parser.add_argument('--data-dir', type=Path,
                        default=ROOT / 'huojian/many_aruco/20261129T065729_010476Z')
    parser.add_argument('--board-config', type=Path,
                        default=ROOT / 'config/aruco_board/many_aruco_20261125.yaml')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'depth_outputs/many_aruco',
                        help='默认写入项目的 depth_outputs/many_aruco')
    parser.add_argument('--pose-mode', choices=('aruco', 'charuco'), default='charuco',
                        help='位姿估计使用 ArUco 标签角点或 ChArUco 棋盘角点（默认 %(default)s）')
    parser.add_argument('--stereo-method', choices=STEREO_METHODS, default='foundation_stereo')
    # fast_foundation_stereo
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--valid-iters', type=int, help='推理迭代次数，默认普通版 32 次、Fast 版 8 次')
    parser.add_argument('--inference-scale', type=float, default=1.0,
                        help='双目网络输入缩放比例（默认 %(default)s）')
    parser.add_argument('--keyframe-min-gap', '--keyframe-stride', type=int, default=min_keyframe_gap,
                        help=f'相邻关键帧的最小原始序号差，至少为 {min_keyframe_gap}（默认 %(default)s）')
    parser.add_argument('--voxel-size-mm', type=float, default=5.0,
                        help='原始融合和全局配准结果的体素大小（毫米，默认 %(default)s）')
    parser.add_argument('--global-registration', type=str.lower, choices=REGISTRATION_METHODS,
                        default='ejrgf', metavar='{None,EJRGF,Graph}',
                        help='关键帧全局配准方法，None 仅按标定板位姿融合（默认 EJRGF）')
    parser.add_argument('--registration-config', type=Path, default=ROOT / 'config/recon/offline.yaml',
                        help='读取 Graph 和 EJRGF 的 global_registration 参数，'
                             '最终融合体素大小由 --voxel-size-mm 指定')
    parser.add_argument('--min-depth-mm', type=float, default=200.0,
                        help='最小深度（毫米，默认 %(default)s）')
    parser.add_argument('--max-depth-mm', type=float, default=2000.0,
                        help='最大深度（毫米，默认 %(default)s）')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--pose-only', action='store_true', help='只保存关键帧的位姿和可视化')
    modes.add_argument('--registration-only', action='store_true',
                       help='读取输出目录中已保存的初始位姿和逐帧点云，仅运行全局配准')
    args = parser.parse_args()
    if args.registration_only and args.global_registration == 'none':
        parser.error('--registration-only 需要使用 Graph 或 EJRGF')
    fast = args.stereo_method == 'fast_foundation_stereo'
    if args.valid_iters is None:
        args.valid_iters = 8 if fast else 32
    if args.keyframe_min_gap < min_keyframe_gap:
        parser.error(f'关键帧最小间隔须至少为 {min_keyframe_gap}')
    if args.valid_iters < 1:
        parser.error('推理迭代次数须为正整数')
    if not 0 < args.inference_scale <= 1:
        parser.error('--inference-scale 须在 (0, 1] 范围内')
    if not np.isfinite(args.voxel_size_mm) or args.voxel_size_mm <= 0:
        parser.error('--voxel-size-mm 须为有限正数')
    if not 0 <= args.min_depth_mm < args.max_depth_mm <= 65535:
        parser.error('16 位毫米深度图要求 0 <= min < max <= 65535 毫米')
    return args


def main():
    args = parse_args()
    output = args.output_dir
    method = REGISTRATION_METHODS[args.global_registration]
    registration_settings = None
    if method and not args.pose_only:
        registration_settings = load_config(args.registration_config)['global_registration'][method]
    if args.registration_only:
        manifest_path = output / REGISTRATION_INPUTS_DIR / INITIAL_POSES_FILE
        if not manifest_path.is_file():
            raise FileNotFoundError(f'缺少配准输入清单：{manifest_path}。请先运行一次完整离线重建。')
        inputs = json.loads(manifest_path.read_text(encoding='utf-8'))
        register_saved_clouds(args, registration_settings, inputs)
        return
    names, stereo_names = frame_names(args.data_dir)
    calibration = RecordingCalibration(args.data_dir / 'calibration.json')
    estimator = make_board_estimator(calibration, args.board_config, args.pose_mode)
    observations = scan_board_observations(args.data_dir, names, calibration, estimator,
                                          args.aruco_count_threshold)
    if not observations:
        raise ValueError(f'没有识别到超过 {args.aruco_count_threshold} 个 ArUco 的 RGB 帧')
    register_boards(estimator, [frame.poses for frame in observations], args.max_joint_views)
    keyframes = select_keyframes(observations, stereo_names, estimator.marker_to_anchor_transforms.keys(),
                                 args.keyframe_min_gap)
    if not keyframes:
        raise ValueError('通过 ArUco 数量筛选的帧中，没有同时具备双目图像和全局位姿的关键帧')
    print(f'选出 {len(keyframes)} 个关键帧（{keyframes[0].name} 至 {keyframes[-1].name}）', flush=True)
    keyframe_path = output / 'keyframe_poses.json'
    pose_dir = output / 'pose_vis'
    poses = save_keyframe_poses(args.data_dir, keyframes, calibration, estimator, pose_dir)
    poses['pose_mode'] = args.pose_mode
    poses['keyframe_min_gap'] = args.keyframe_min_gap
    poses['keyframe_stride'] = args.keyframe_min_gap
    poses['aruco_count_threshold_exclusive'] = args.aruco_count_threshold
    poses['calibration_frames'] = [dict(frame_index=frame.frame_index, image=frame.name,
                                        aruco_count=frame.aruco_count) for frame in observations]
    records = poses['keyframes']
    print(f"世界锚点板 {poses['world_anchor_board_id']}，已定位 {len(records)} 个关键帧", flush=True)
    print(f'位姿可视化已保存：{pose_dir}', flush=True)

    depth_dir = output / 'depth_rgb_mm'
    if not args.pose_only:
        poses['reconstruction_settings'] = dict(
            stereo_method=args.stereo_method, valid_iters=args.valid_iters,
            inference_scale=args.inference_scale, voxel_size_mm=args.voxel_size_mm,
            global_registration=args.global_registration,
            depth_range_mm=[args.min_depth_mm, args.max_depth_mm], depth_png_unit='mm', depth_npy_unit='mm',
        )
    keyframe_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                             encoding='utf-8')
    print(f'关键帧位姿已保存：{keyframe_path}', flush=True)
    if not args.pose_only:
        depth_vis_dir = output / 'depth_rgb_vis'
        depth_npy_dir = output / 'depth_rgb_npy'
        save_depth_maps(args, calibration, [frame.name for frame in keyframes],
                        depth_dir, depth_vis_dir, depth_npy_dir)
        print(f'RGB 对齐深度图已保存：{depth_dir}', flush=True)
        print(f'深度可视化已保存：{depth_vis_dir}，NPY 已保存：{depth_npy_dir}', flush=True)
        reconstruct_clouds(args, calibration, records, depth_dir, registration_settings)


if __name__ == '__main__':
    main()

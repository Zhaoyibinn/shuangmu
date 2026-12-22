from pathlib import Path

import cv2
import numpy as np
import yaml

from Recon.Aruco_pose import Aruco_pose_Estimater
from Recon.config_loader import load_config


class CharucoPoseEstimator(Aruco_pose_Estimater):
    def __init__(self, camera_matrix, dist_coeffs, image_size, marker_length,
                 layouts, board_size, square_length, dictionary):
        super().__init__(camera_matrix, dist_coeffs, marker_length, image_size=image_size,
                         aruco_dict=dictionary, board_marker_layouts=layouts)
        self.charuco_detectors = {}
        self.charuco_object_points = {}

        for board_id, layout in self.board_marker_layouts.items():
            # OpenCV fills the white squares from left to right, top to bottom.
            marker_ids = sorted(layout,
                                key=lambda marker_id: (-layout[marker_id][1], layout[marker_id][0]))
            board = cv2.aruco.CharucoBoard(board_size, square_length, marker_length,
                                          self.aruco_dict, np.asarray(marker_ids, dtype=np.int32))
            marker_centers = np.asarray(board.getObjPoints()).mean(axis=1)
            corners = board.getChessboardCorners()
            # Keep the existing origin at the board center, with +X right and +Y up.
            for points in (marker_centers, corners):
                points[:, :2] -= np.asarray(board_size) * (square_length / 2)
                points[:, 1] *= -1
            if not np.allclose(marker_centers, [layout[marker_id] for marker_id in marker_ids], atol=1e-4):
                raise ValueError(f'板 {board_id} 的标签中心与 ChArUco 棋盘布局不符')
            self.charuco_detectors[board_id] = cv2.aruco.CharucoDetector(board)
            self.charuco_object_points[board_id] = corners

    @classmethod
    def from_board_config(cls, camera_matrix, dist_coeffs, image_size, board_config,
                          fallback_marker_length=None):
        config = yaml.safe_load(Path(board_config).read_text(encoding='utf-8'))
        if not isinstance(config, dict):
            raise ValueError(f'{board_config} 须提供板配置映射')
        if 'defaults' in config:
            config = load_config(board_config)
        charuco = config.get('charuco')
        if charuco is None and fallback_marker_length is not None:
            marker_length = config.get('aruco_length', fallback_marker_length)
            return Aruco_pose_Estimater(camera_matrix, dist_coeffs, marker_length, image_size=image_size,
                                       board_marker_layouts=config['boards'])
        if not isinstance(charuco, dict):
            raise ValueError(f'{board_config} 须提供 charuco 配置项')
        marker_length = float(config.get('aruco_length', 0))
        if not np.isfinite(marker_length) or marker_length <= 0:
            raise ValueError(f'{board_config} 须提供正的 aruco_length（毫米）')
        square_length = float(charuco['square_length'])
        if not np.isfinite(square_length) or square_length <= marker_length:
            raise ValueError(f'{board_config} 的 charuco.square_length 须大于 aruco_length（毫米）')
        dictionary = getattr(cv2.aruco, charuco['dictionary'])
        return cls(camera_matrix, dist_coeffs, image_size, marker_length, config['boards'],
                   tuple(charuco['squares']), square_length, dictionary)

    def estimate_marker_poses(self, gray):
        corners, ids, _ = self.detector.detectMarkers(gray)
        markers = self.collect_detected_markers(corners, ids)
        poses = {}
        params = cv2.aruco.CharucoParameters()
        # Live images can have a different resolution from the calibration images.
        params.cameraMatrix = self.camera_matrix
        params.distCoeffs = self.dist_coeffs
        for board_id, detector in self.charuco_detectors.items():
            marker_ids = sorted(self.board_marker_layouts[board_id].keys() & markers.keys())
            if len(marker_ids) < params.minMarkers:
                continue

            marker_corners = [markers[marker_id]['corners'].reshape(1, 4, 2) for marker_id in marker_ids]
            detector.setCharucoParameters(params)
            charuco_corners, charuco_ids, _, _ = detector.detectBoard(
                gray, markerCorners=marker_corners, markerIds=np.asarray(marker_ids, dtype=np.int32))
            if (charuco_ids is None or len(charuco_ids) < 4
                    or detector.getBoard().checkCharucoCornersCollinear(charuco_ids)):
                continue

            pose = self.estimate_pose_from_correspondences(
                self.charuco_object_points[board_id][charuco_ids.ravel()], charuco_corners)
            if pose is not None:
                pose.update(corners=corners, ids=ids, board_id=board_id, marker_id=board_id,
                            visible_board_marker_ids=marker_ids, charuco_ids=charuco_ids,
                            area=sum(markers[marker_id]['area'] for marker_id in marker_ids))
                poses[board_id] = pose
        return corners, ids, poses

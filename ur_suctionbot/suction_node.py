#!/usr/bin/env python3
"""Suction grasp scoring node.

Subscribes to camera topics and a masked point cloud from the segmentation
node, then scores candidate suction points per object using one of three
geometric methods (KNN, Sobel, RANSAC).

Subscribes:
  /ur_suctionbot/camera/depth/image_raw
  /ur_suctionbot/camera/color/image_raw
  /ur_suctionbot/camera/camera_info
  /ur_suctionbot/segmentation/points

Publishes:
  /ur_suctionbot/suction/scores          (SuctionScore)
  /ur_suctionbot/suction/best            (GraspCandidate)
  /ur_suctionbot/suction/candidates      (GraspCandidateArray)
  /ur_suctionbot/suction/grasp_markers   (MarkerArray)
  /ur_suctionbot/suction/visualization   (PointCloud2)

Service:
  /ur_suctionbot/suction/compute         (ComputeSuction)
"""

import math
import struct

import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from geometry_msgs.msg import Point, Quaternion
from visualization_msgs.msg import MarkerArray, Marker
from std_srvs.srv import Trigger

from ur_suctionbot.msg import SuctionScore, GraspCandidate, GraspCandidateArray
from ur_suctionbot.srv import ComputeSuction
from ur_suctionbot.knn import score_knn
from ur_suctionbot.sobel import score_sobel
from ur_suctionbot.ransac import score_ransac


class SuctionNode(Node):
    def __init__(self):
        super().__init__('suction_node')

        self.declare_parameter('method',          'knn')
        self.declare_parameter('threshold',        0.5)
        self.declare_parameter('knn_k',            30)
        self.declare_parameter('std_win',          25)
        self.declare_parameter('cup_diameter_mm',  30.0)
        self.declare_parameter('ransac_iters',     50)
        self.declare_parameter('ransac_tol_mm',    3.0)
        self.declare_parameter('depth_scale',      0.001)
        self.declare_parameter('tilt_theta_max_deg', 15.0)
        self.declare_parameter('tilt_band_deg',       5.0)
        self.declare_parameter('sigma_tol', 0.15)
        self._load_params()

        # Camera intrinsics, filled by _info_cb
        self.fx = self.fy = self.cx = self.cy = None

        self._last_depth = None
        self._last_header = None
        self._last_color = None

        self._masked_points = None
        self._masked_stamp = None

        # Approach direction, refined once the ground plane is estimated
        self._approach = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self._ground_estimated = False

        self.sub_depth = self.create_subscription(
            Image, '/ur_suctionbot/camera/depth/image_raw', self._depth_cb, 10)
        self.sub_color = self.create_subscription(
            Image, '/ur_suctionbot/camera/color/image_raw', self._color_cb, 10)
        self.sub_info = self.create_subscription(
            CameraInfo, '/ur_suctionbot/camera/camera_info', self._info_cb, 1)
        self.sub_masked = self.create_subscription(
            PointCloud2, '/ur_suctionbot/segmentation/points', self._masked_points_cb, 5)

        self.pub_scores = self.create_publisher(
            SuctionScore, '/ur_suctionbot/suction/scores', 5)
        self.pub_best = self.create_publisher(
            GraspCandidate, '/ur_suctionbot/suction/best', 5)
        self.pub_viz = self.create_publisher(
            PointCloud2, '/ur_suctionbot/suction/visualization', 5)
        self.pub_candidates = self.create_publisher(
            GraspCandidateArray, '/ur_suctionbot/suction/candidates', 5)
        self.pub_markers = self.create_publisher(
            MarkerArray, '/ur_suctionbot/suction/grasp_markers', 5)

        self.srv_compute = self.create_service(
            ComputeSuction, '/ur_suctionbot/suction/compute', self._compute_cb)
        self.srv_clear = self.create_service(Trigger, '/ur_suctionbot/suction/clear_mask', self._clear_cb)

        self.get_logger().info(f'Suction node ready [method={self.method}]')

    def _load_params(self):
        self.method        = self.get_parameter('method').value
        self.threshold     = self.get_parameter('threshold').value
        self.knn_k         = self.get_parameter('knn_k').value
        self.std_win       = self.get_parameter('std_win').value
        self.cup_mm        = self.get_parameter('cup_diameter_mm').value
        self.ransac_iters  = self.get_parameter('ransac_iters').value
        self.ransac_tol_mm = self.get_parameter('ransac_tol_mm').value
        self.depth_scale   = self.get_parameter('depth_scale').value
        self.tilt_theta_max_deg = self.get_parameter('tilt_theta_max_deg').value
        self.tilt_band_deg      = self.get_parameter('tilt_band_deg').value
        self.sigma_tol = self.get_parameter('sigma_tol').value
    # ----- Callbacks ---------------------------------------------------------

    def _info_cb(self, msg: CameraInfo):
        self.fx = msg.k[0]
        self.cx = msg.k[2]
        self.fy = msg.k[4]
        self.cy = msg.k[5]
        self.get_logger().info(
            f'Camera intrinsics loaded: fx={self.fx:.2f} fy={self.fy:.2f} '
            f'cx={self.cx:.2f} cy={self.cy:.2f}', once=True)

    def _depth_cb(self, msg: Image):
        self._last_depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(
            msg.height, msg.width)
        self._last_header = msg.header

    def _color_cb(self, msg: Image):
        return

    def _masked_points_cb(self, msg: PointCloud2):
        self._masked_points = msg
        self._masked_stamp = msg.header.stamp

    def _clear_cb(self, request, response):
        self.clear_mask()
        response.success = True
        response.message = 'Mask cleared'
        return response

    # ----- Geometry ----------------------------------------------------------

    def _estimate_ground_plane(self, xyz: np.ndarray):
        """Fit the ground plane with RANSAC and derive the approach direction."""
        import sys
        sys.modules.setdefault('open3d.ml', type(sys)('open3d.ml'))
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))

        plane_model, _ = pcd.segment_plane(
            distance_threshold=0.01, ransac_n=3, num_iterations=100)

        # plane_model = [a, b, c, d] for ax + by + cz + d = 0; normal = [a, b, c]
        normal = np.array(plane_model[:3], dtype=np.float32)
        normal = normal / (np.linalg.norm(normal) + 1e-9)

        # Make the normal point toward the camera (+Z), then approach from above
        if normal[2] < 0:
            normal = -normal
        self._approach = -normal
        self._ground_estimated = True

        self.get_logger().info(
            f'Ground plane estimated: normal={normal}, approach={self._approach}')

    def backproject(self, depth: np.ndarray):
        """Convert a depth image to a 3D point cloud in camera frame."""
        H, W = depth.shape
        d = depth.astype(np.float64) * self.depth_scale
        valid = (d > 0) & np.isfinite(d)

        v_idx, u_idx = np.where(valid)
        z = d[valid]
        x = (u_idx - self.cx) * z / self.fx
        y = (v_idx - self.cy) * z / self.fy

        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        return xyz, u_idx.astype(np.int32), v_idx.astype(np.int32), H, W

    def from_masked_pointcloud(self, msg):
        """Parse a masked PointCloud2. Fields: x y z u v mask_id, point_step=24."""
        point_dtype = np.dtype([
            ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
            ('u', '<i4'), ('v', '<i4'), ('mask_id', '<i4'),
        ])

        arr = np.frombuffer(bytes(msg.data), dtype=point_dtype, count=msg.width)
 
        xyz     = np.empty((msg.width, 3), dtype=np.float32)
        xyz[:, 0] = arr['x']
        xyz[:, 1] = arr['y']
        xyz[:, 2] = arr['z']
        u       = arr['u'].astype(np.int32)
        v       = arr['v'].astype(np.int32)
        mask_id = arr['mask_id'].astype(np.int32)
 
        H = int(self.cy * 2) if self.cy else 480
        W = int(self.cx * 2) if self.cx else 848
        return xyz, u, v, mask_id, H, W

    def clear_mask(self):
        self._masked_points = None
        self._ground_estimated = False

    # ----- Scoring -----------------------------------------------------------

    def _compute_win(self, xyz: np.ndarray) -> int:
        """Std-filter window in pixels.

        std_win > 0 uses the manual size; std_win == 0 derives it from the cup
        diameter and median depth.
        """
        if self.std_win > 0:
            return self.std_win | 1  # force odd

        if self.cup_mm > 0 and xyz is not None and len(xyz) > 0:
            median_depth = float(np.median(xyz[:, 2]))
            if median_depth > 0:
                win_px = int(round((self.cup_mm / 1000.0) * self.fx / median_depth))
                win_px = max(3, win_px | 1)
                win_px = min(101, win_px)
                self.get_logger().debug(
                    f'Cup {self.cup_mm}mm @ {median_depth:.2f}m = {win_px}px window')
                return win_px
        return 25

    def _compute_scores(self, method, threshold, theta_max_deg, band_deg, sigma_tol):
        xyz_all, u_all, v_all, mask_ids, H, W = self.from_masked_pointcloud(
            self._masked_points)

        if not self._ground_estimated and self._last_depth is not None:
            try:
                full_xyz, _, _, _, _ = self.backproject(self._last_depth)
                self._estimate_ground_plane(full_xyz)
            except Exception as e:
                self.get_logger().warn(f'Ground plane estimation failed: {e}')

        approach = self._approach
        unique_ids = np.unique(mask_ids)
        self.get_logger().info(
            f'Scoring method={method} | objects={len(unique_ids)} | '
            f'total points={len(xyz_all)}')

        all_scores = np.zeros(len(xyz_all), dtype=np.float32)
        candidates = []  # (object_id, global_idx, score)

        for obj_id in unique_ids:
            sel = mask_ids == obj_id
            xyz = xyz_all[sel]
            u = u_all[sel]
            v = v_all[sel]
            idxs = np.where(sel)[0]

            win = self._compute_win(xyz)
            self.get_logger().info(
                f'  object {obj_id}: {len(xyz)} pts | win={win}px | running {method}')

            if method == 'knn':
                obj_scores = score_knn(xyz, u, v, H, W, self.knn_k, win, approach, theta_max_deg, band_deg, sigma_tol)
            elif method == 'sobel':
                obj_scores = score_sobel(xyz, u, v, H, W, win, approach, theta_max_deg, band_deg, sigma_tol)
            elif method == 'ransac':
                cup = self.cup_mm if self.cup_mm > 0 else None
                obj_scores = score_ransac(
                    xyz, u, v, H, W, win, cup, self.ransac_iters,
                    self.ransac_tol_mm, approach, self.fx, theta_max_deg, band_deg)
            else:
                raise ValueError(f'Unknown method: {method}')

            # Average scores within the cup footprint
            smoothed = self._smooth_scores(obj_scores, u, v, H, W, win)
            all_scores[idxs] = smoothed

            # among patches clearing the sealing-quality threshold, choose the one with the smallest horizontal lever arm to the object centroid
            gate = smoothed >= threshold
            if np.any(gate):
                centroid = xyz.mean(axis=0)                       # object centroid (CoM proxy)
                a = approach / (np.linalg.norm(approach) + 1e-9)
                d = xyz - centroid
                d_horiz = d - np.outer(d @ a, a)                  # offset perpendicular to lift
                dist = np.linalg.norm(d_horiz, axis=1)
                dist[~gate] = np.inf                              # exclude sub-threshold points
                best_local = int(np.argmin(dist))
            else:
                best_local = int(np.argmax(smoothed))
            candidates.append((int(obj_id), idxs[best_local], float(smoothed[best_local])))

            self.get_logger().info(
                f'  object {obj_id}: best score = {smoothed[best_local]:.3f}')

        return all_scores, xyz_all, u_all, v_all, candidates

    def _smooth_scores(self, scores, u, v, H, W, win):
        """Average scores within the window using an image-space box filter."""
        if win < 3:
            return scores
        img = np.zeros((H, W), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)
        img[v, u] = scores
        cnt[v, u] = 1.0
        sum_img = cv2.boxFilter(img, -1, (win, win), normalize=False)
        sum_cnt = cv2.boxFilter(cnt, -1, (win, win), normalize=False)
        sum_cnt[sum_cnt == 0] = 1.0
        return (sum_img / sum_cnt)[v, u]

    # ----- Service -----------------------------------------------------------

    def _compute_cb(self, request, response):
        import copy
        viz_header = copy.copy(self._last_header)
        
        if self._last_depth is None:
            response.success = False
            response.message = 'No depth frame received yet'
            return response
        if self.fx is None:
            response.success = False
            response.message = 'Waiting for camera intrinsics'
            return response
        
        if self._masked_points is None:
            import time
            deadline = time.monotonic() + 2.0
            while self._masked_points is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if self._masked_points is None:
                response.success = False
                response.message = 'No masked point cloud received'
                return response

        method = request.method or self.method
        threshold = request.threshold or self.threshold
        theta_max_deg = request.theta_max_deg or self.tilt_theta_max_deg
        band_deg      = request.band_deg or self.tilt_band_deg
        sigma_tol     = request.sigma_tol or self.sigma_tol
        if request.cup_diameter_mm > 0:
            self.cup_mm = request.cup_diameter_mm

        try:
            scores, xyz, u, v, candidates = self._compute_scores(method, threshold, theta_max_deg, band_deg, sigma_tol)
            
            viz_header.stamp = self.get_clock().now().to_msg()
            self._publish_candidates(candidates, xyz, scores, viz_header)

            best_obj_id, best_idx, best_score = max(candidates, key=lambda c: c[2])
            best_pt = xyz[best_idx]

            score_msg = SuctionScore()
            score_msg.header = viz_header
            score_msg.scores = scores.tolist()
            score_msg.method = method
            score_msg.threshold = threshold
            score_msg.points = [
                Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in xyz]

            grasp = GraspCandidate()
            grasp.header = viz_header
            grasp.score = float(scores[best_idx])
            grasp.method = method
            grasp.cup_diameter_mm = self.cup_mm
            grasp.pose.header = self._last_header
            grasp.pose.pose.position = Point(
                x=float(best_pt[0]), y=float(best_pt[1]), z=float(best_pt[2]))
            grasp.pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)

            self.pub_scores.publish(score_msg)
            self.pub_best.publish(grasp)
            self.publish_visualization(scores, xyz, viz_header)

            response.success = True
            response.message = f'Best score: {grasp.score:.3f}'
            response.best_candidate = grasp
        except Exception as e:
            response.success = False
            response.message = str(e)
            self.get_logger().error(f'Scoring failed: {e}')

        return response

    # ----- Visualization -----------------------------------------------------

    def _score_to_rgb(self, t: float):
        """Map a score in [0, 1] to BGR: blue (low) -> red (high)."""
        t = max(0.0, min(1.0, t))
        r = max(0.0, min(1.0, 1.5 - abs(t - 0.75) * 4))
        g = max(0.0, min(1.0, 1.5 - abs(t - 0.50) * 4))
        b = max(0.0, min(1.0, 1.5 - abs(t - 0.25) * 4))
        return int(r * 255), int(g * 255), int(b * 255)

    def publish_visualization(self, scores: np.ndarray, xyz: np.ndarray, header):
        """Publish the scored point cloud as a coloured PointCloud2 for RViz2."""
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]

        data = []
        for i in range(len(xyz)):
            x, y, z = xyz[i]
            r, g, b = self._score_to_rgb(float(scores[i]))
            rgb_int = (r << 16) | (g << 8) | b
            rgb_float = struct.unpack('f', struct.pack('I', rgb_int))[0]
            data.append(struct.pack('ffff', x, y, z, rgb_float))

        msg = PointCloud2()
        msg.header = header
        msg.height = 1
        msg.width = len(xyz)
        msg.fields = fields
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = 16 * len(xyz)
        msg.data = b''.join(data)
        msg.is_dense = True
        self.pub_viz.publish(msg)

    def _approach_quaternion(self, normal: np.ndarray):
        """Quaternion rotating RViz's default +X arrow onto the approach normal."""
        default = np.array([1.0, 0.0, 0.0])
        n = normal / (np.linalg.norm(normal) + 1e-9)

        axis = np.cross(default, n)
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-6:
            return Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)  # already parallel

        axis = axis / axis_norm
        angle = math.acos(float(np.clip(np.dot(default, n), -1.0, 1.0)))
        s = math.sin(angle / 2)
        return Quaternion(
            x=float(axis[0] * s), y=float(axis[1] * s),
            z=float(axis[2] * s), w=float(math.cos(angle / 2)))

    def _publish_candidates(self, candidates, xyz, scores, header):
        """Publish a GraspCandidateArray and the matching RViz MarkerArray."""
        quat = self._approach_quaternion(self._approach)

        arr = GraspCandidateArray()
        arr.header = header

        marker_arr = MarkerArray()
        delete_marker = Marker()
        delete_marker.action = Marker.DELETEALL
        marker_arr.markers.append(delete_marker)

        for i, (obj_id, best_idx, best_score) in enumerate(candidates):
            pt = xyz[best_idx]

            grasp = GraspCandidate()
            grasp.header = header
            grasp.score = float(best_score)
            grasp.method = self.method
            grasp.cup_diameter_mm = self.cup_mm
            grasp.pose.header = header
            grasp.pose.pose.position = Point(
                x=float(pt[0]), y=float(pt[1]), z=float(pt[2]))
            grasp.pose.pose.orientation = quat
            arr.candidates.append(grasp)

            # Approach-direction arrow
            arrow = Marker()
            arrow.header = header
            arrow.ns = 'grasp_candidates'
            arrow.id = i
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.pose = grasp.pose.pose
            arrow.scale.x = 0.08  # shaft length
            arrow.scale.y = 0.01  # shaft diameter
            arrow.scale.z = 0.01  # head diameter
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.0, 1.0, 0.3, 1.0
            marker_arr.markers.append(arrow)

            # Grasp-point sphere
            sphere = Marker()
            sphere.header = header
            sphere.ns = 'grasp_points'
            sphere.id = i + 1000
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position = grasp.pose.pose.position
            sphere.pose.orientation = quat
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.02
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = 1.0, 0.8, 0.0, 1.0
            marker_arr.markers.append(sphere)

            # Score label
            text = Marker()
            text.header = header
            text.ns = 'grasp_labels'
            text.id = i + 2000
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position = Point(
                x=float(pt[0]), y=float(pt[1]), z=float(pt[2]) - 0.05)
            text.scale.z = 0.03
            text.color.r, text.color.g, text.color.b, text.color.a = 1.0, 1.0, 1.0, 1.0
            text.text = f'obj{obj_id} {best_score:.2f}'
            marker_arr.markers.append(text)

        self.pub_candidates.publish(arr)
        self.pub_markers.publish(marker_arr)
        self.get_logger().info(f'Published {len(candidates)} grasp candidate(s)')


def main(args=None):
    rclpy.init(args=args)
    node = SuctionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
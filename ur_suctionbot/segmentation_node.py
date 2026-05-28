#!/usr/bin/env python3
"""segmentation_node

Gemini detection + SAM2 segmentation service for the UR suction bot.
On service call: runs Gemini to detect objects, SAM2 to refine masks, then
publishes a visualization overlay and a masked point cloud.

Subscribes:
  /ur_suctionbot/camera/color/image_raw   sensor_msgs/Image
  /ur_suctionbot/camera/depth/image_raw   sensor_msgs/Image
  /ur_suctionbot/camera/camera_info       sensor_msgs/CameraInfo

Publishes:
  /ur_suctionbot/segmentation/overlay     sensor_msgs/Image       (BGR)
  /ur_suctionbot/segmentation/points      sensor_msgs/PointCloud2 (masked only)

Service:
  /ur_suctionbot/segmentation/segment     ur_suctionbot/srv/Segment
"""

import os
import json
import struct
import time

import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header

from ur_suctionbot.srv import Segment


SAM2_CHECKPOINT = os.path.expanduser('~/sam2/checkpoints/sam2.1_hiera_tiny.pt')
SAM2_CFG = 'configs/sam2.1/sam2.1_hiera_t.yaml'

DEFAULT_PROMPT = (
    'Detect all aseptic beverage containers / tetrapaks in this image, including '
    'crushed or deformed ones. Be sure to differentiate between cartons and bottles, '
    'especially white. Return ONLY a JSON array: '
    '[{"label": "object", "confidence": 0.0, "box_2d": [y0, x0, y1, x1]}] '
    'box_2d must be normalized integers 0-1000. If nothing found return: []'
)

COLORS_BGR = [
    (0, 220, 80), (255, 200, 0), (0, 200, 255),
    (255, 100, 0), (200, 0, 255), (0, 255, 200),
]


class SegmentationNode(Node):
    def __init__(self):
        super().__init__('segmentation_node')

        self.declare_parameter('sam2_checkpoint', SAM2_CHECKPOINT)
        self.declare_parameter('sam2_cfg', SAM2_CFG)
        self.declare_parameter('gemini_model', 'gemini-robotics-er-1.6-preview')
        self.declare_parameter('depth_scale', 0.001)
        self.declare_parameter('gemini_prompt', DEFAULT_PROMPT)

        self.checkpoint = self.get_parameter('sam2_checkpoint').value
        self.sam2_cfg = self.get_parameter('sam2_cfg').value
        self.gemini_model = self.get_parameter('gemini_model').value
        self.depth_scale = self.get_parameter('depth_scale').value
        self.prompt = self.get_parameter('gemini_prompt').value

        self._last_color = None
        self._last_depth = None
        self._last_header = None
        self._fx = self._fy = self._cx = self._cy = None

        self.create_subscription(Image, '/ur_suctionbot/camera/color/image_raw', self._color_cb, 5)
        self.create_subscription(Image, '/ur_suctionbot/camera/depth/image_raw', self._depth_cb, 5)
        self.create_subscription(CameraInfo, '/ur_suctionbot/camera/camera_info', self._info_cb, 1)

        self.pub_overlay = self.create_publisher(Image, '/ur_suctionbot/segmentation/overlay', 5)
        self.pub_points = self.create_publisher(PointCloud2, '/ur_suctionbot/segmentation/points', 5)

        self.create_service(Segment, '/ur_suctionbot/segmentation/segment', self._segment_cb)

        self._load_models()
        self.get_logger().info('Segmentation node ready')

    # ── Subscribers ───────────────────────────────────────────────────────────

    def _color_cb(self, msg: Image):
        self._last_color = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        self._last_header = msg.header

    def _depth_cb(self, msg: Image):
        self._last_depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)

    def _info_cb(self, msg: CameraInfo):
        self._fx, self._cx = msg.k[0], msg.k[2]
        self._fy, self._cy = msg.k[4], msg.k[5]

    # ── Model setup ───────────────────────────────────────────────────────────

    def _load_models(self):
        self.get_logger().info('Loading SAM2...')
        import torch
        import sys
        sys.modules.setdefault('open3d.ml', type(sys)('open3d.ml'))

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam2_dir = os.path.expanduser('~/sam2')
        orig_dir = os.getcwd()
        os.chdir(sam2_dir)
        try:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model = build_sam2(self.sam2_cfg, self.checkpoint, device=device)
            self._predictor = SAM2ImagePredictor(model)
        finally:
            os.chdir(orig_dir)
        self.get_logger().info(f'SAM2 ready on {device}')

        from google import genai
        api_key = os.environ.get('GEMINI_API_KEY', '')
        if not api_key:
            raise RuntimeError('GEMINI_API_KEY environment variable not set')
        self._gemini = genai.Client(api_key=api_key)
        self.get_logger().info('Gemini ready')

    # ── Gemini detection ──────────────────────────────────────────────────────

    def _gemini_detect(self, img_rgb: np.ndarray):
        """Run Gemini on an RGB image, return (detections, pixel_boxes)."""
        from PIL import Image as PILImage
        H, W = img_rgb.shape[:2]

        response = self._gemini.models.generate_content(
            model=self.gemini_model,
            contents=[self.prompt, PILImage.fromarray(img_rgb)],
        )
        detections = self._parse_gemini(response.text)

        boxes_px = []
        for d in detections:
            box = d.get('box_2d')
            if not box or len(box) != 4:
                continue
            y0, x0, y1, x1 = box
            boxes_px.append((
                int(x0 / 1000 * W), int(y0 / 1000 * H),
                int(x1 / 1000 * W), int(y1 / 1000 * H),
            ))
        return detections, boxes_px

    def _parse_gemini(self, text: str):
        try:
            text = text.strip()
            if '```' in text:
                text = text.split('```')[1]
                if text.startswith('json'):
                    text = text[4:]
            result = json.loads(text.strip())
            return result if isinstance(result, list) else []
        except Exception as e:
            self.get_logger().warn(f'Gemini parse error: {e}')
            return []

    # ── SAM2 segmentation ─────────────────────────────────────────────────────

    def _sam2_segment(self, img_rgb: np.ndarray, boxes):
        """Run SAM2 per box, return a list of boolean masks."""
        if not boxes:
            return []
        self._predictor.set_image(img_rgb)
        masks = []
        for x0, y0, x1, y1 in boxes:
            m, scores, _ = self._predictor.predict(
                box=np.array([[x0, y0, x1, y1]], dtype=np.float32),
                multimask_output=True,
            )
            masks.append(m[int(np.argmax(scores))].astype(bool))
        return masks

    # ── Visualization ─────────────────────────────────────────────────────────

    def build_overlay(self, img_rgb, detections, boxes_px, masks):
        """Draw SAM2 masks and Gemini boxes onto the image, return BGR."""
        vis = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR).copy()

        overlay = vis.copy()
        for i, mask in enumerate(masks):
            overlay[mask] = COLORS_BGR[i % len(COLORS_BGR)]
        cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)

        for i, (det, (x0, y0, x1, y1)) in enumerate(zip(detections, boxes_px)):
            color = COLORS_BGR[i % len(COLORS_BGR)]
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
            label = f"{det.get('label', '?')} {det.get('confidence', 0):.2f}"
            cv2.putText(vis, label, (x0, max(y0 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        for i, mask in enumerate(masks):
            color = COLORS_BGR[i % len(COLORS_BGR)]
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, color, 2)

        return vis

    # ── Point cloud ───────────────────────────────────────────────────────────

    def _build_masked_pointcloud(self, depth, masks, header) -> PointCloud2:
        """Back-project masked depth pixels, tagging each with its mask_id."""
        d = depth.astype(np.float64) * self.depth_scale

        point_dtype = np.dtype([
            ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
            ('u', '<i4'), ('v', '<i4'), ('mask_id', '<i4'),
        ])

        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='u', offset=12, datatype=PointField.INT32, count=1),
            PointField(name='v', offset=16, datatype=PointField.INT32, count=1),
            PointField(name='mask_id', offset=20, datatype=PointField.INT32, count=1),
        ]

        chunks = []
        for mid, mask in enumerate(masks):
            valid = mask & (d > 0) & np.isfinite(d)
            v_idx, u_idx = np.where(valid)
            if len(u_idx) == 0:
                continue
            z = d[valid]
            arr = np.empty(len(u_idx), dtype=point_dtype)
            arr['x'] = (u_idx - self._cx) * z / self._fx
            arr['y'] = (v_idx - self._cy) * z / self._fy
            arr['z'] = z
            arr['u'] = u_idx
            arr['v'] = v_idx
            arr['mask_id'] = mid
            chunks.append(arr)
            self.get_logger().info(f'  mask {mid}: {len(u_idx)} points')

        points = np.concatenate(chunks) if chunks else np.empty(0, dtype=point_dtype)
        total = len(points)

        msg = PointCloud2()
        msg.header = header
        msg.height = 1
        msg.width = total
        msg.fields = fields
        msg.is_bigendian = False
        msg.point_step = 24
        msg.row_step = 24 * total
        msg.data = points.tobytes()
        msg.is_dense = True
        return msg

    # ── Service callback ──────────────────────────────────────────────────────

    def _segment_cb(self, request, response):
        if self._last_color is None or self._last_depth is None:
            response.success = False
            response.message = 'No frames received yet'
            return response
        if self._fx is None:
            response.success = False
            response.message = 'Waiting for camera intrinsics'
            return response

        try:
            img_rgb = self._last_color.copy()
            depth   = self._last_depth.copy()
            header  = self._last_header
            H, W    = img_rgb.shape[:2]

            if request.prompt:
                self.prompt = request.prompt

            # ── Gemini (timed) ────────────────────────────────────────────────
            self.get_logger().info('Running Gemini detection...')
            t0 = time.perf_counter()
            detections, boxes_px = self._gemini_detect(img_rgb)
            vlm_ms = (time.perf_counter() - t0) * 1000.0
            self.get_logger().info(
                f'Gemini found {len(detections)} object(s) in {vlm_ms:.1f} ms')

            # ── SAM2 (timed) ──────────────────────────────────────────────────
            self.get_logger().info('Running SAM2 segmentation...')
            t1 = time.perf_counter()
            masks = self._sam2_segment(img_rgb, boxes_px)
            sam_ms = (time.perf_counter() - t1) * 1000.0
            self.get_logger().info(
                f'SAM2 produced {len(masks)} mask(s) in {sam_ms:.1f} ms')

            # ── Overlay + point cloud ─────────────────────────────────────────
            overlay_bgr = self.build_overlay(img_rgb, detections, boxes_px, masks)
            overlay_msg = Image()
            overlay_msg.header = header
            overlay_msg.height = H
            overlay_msg.width  = W
            overlay_msg.encoding = 'bgr8'
            overlay_msg.step = W * 3
            overlay_msg.data = overlay_bgr.tobytes()
            self.pub_overlay.publish(overlay_msg)

            num_points = 0
            if masks:
                pc_msg = self._build_masked_pointcloud(depth, masks, header)
                self.pub_points.publish(pc_msg)
                num_points = pc_msg.width
                self.get_logger().info(
                    f'Published {num_points} masked points across {len(masks)} object(s)')
            else:
                self.get_logger().warn('No valid mask pixels - not publishing points')

            # ── Build labeled mask (uint8: 0=background, k+1=object k) ────────
            # NOTE: supports up to 255 objects per frame (uint8 limit).
            labeled = np.zeros((H, W), dtype=np.uint8)
            for k, m in enumerate(masks):
                labeled[m] = k + 1
            mask_msg = Image()
            mask_msg.header   = header
            mask_msg.height   = H
            mask_msg.width    = W
            mask_msg.encoding = 'mono8'
            mask_msg.step     = W
            mask_msg.data     = labeled.tobytes()

            # ── Bounding boxes as JSON sidecar ────────────────────────────────
            boxes_payload = []
            for det, (x0, y0, x1, y1) in zip(detections, boxes_px):
                boxes_payload.append({
                    'label':      det.get('label', '?'),
                    'confidence': float(det.get('confidence', 0.0)),
                    'box':        [int(x0), int(y0), int(x1), int(y1)],
                })

            # ── Populate response ─────────────────────────────────────────────
            response.success     = True
            response.message     = f'Detected {len(detections)} object(s), masked {num_points} pixels'
            response.num_objects = len(detections)
            response.mask        = mask_msg
            response.boxes_json  = json.dumps(boxes_payload)
            response.vlm_time_ms = float(vlm_ms)
            response.sam_time_ms = float(sam_ms)

        except Exception as e:
            import traceback
            traceback.print_exc()
            response.success = False
            response.message = str(e)

        return response


def main(args=None):
    rclpy.init(args=args)
    node = SegmentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
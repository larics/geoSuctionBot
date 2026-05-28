#!/usr/bin/env python3
"""Operator GUI for the suction pipeline.

Drives the camera, segmentation, suction-scoring and arm nodes over their
services/action. Run with:  ros2 run ur_suctionbot gui_node.py

Logging model (3-level hierarchy):
  trial_id   physical scene  — one object, one pose, one deform level
             (bumped manually with "New trial")
  frame_id   one segmentation — auto-increments on every Segment; groups the
             per-method Compute rows that share a single frozen point cloud
  repeat_idx Compute index within the current frame — resets on each Segment

A saved frame (RGB/depth/mask/bbox) is written once per Segment and shared by
every Compute row of that frame (image_name column).
"""

import csv
import json
import os
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from ur_suctionbot.srv import ComputeSuction, Segment
from ur_suctionbot.action import ExecuteGrasp
from ur_suctionbot.msg import GraspCandidate


TRACKED_NODES = ('camera_node', 'segmentation_node', 'suction_node', 'arm_node')

OK_COLOR   = '#00cc44'
DOWN_COLOR = '#cc2200'
IDLE_COLOR = 'gray'

CSV_HEADER = [
    'experiment', 'timestamp', 'trial_id', 'frame_id', 'repeat_idx', 'trial_note',
    'image_name', 'method', 'deformation_level',
    'vlm_ms', 'sam_ms', 'scoring_ms', 'total_ms',
    'grasp_x', 'grasp_y', 'grasp_z', 'score', 'num_objects',
    'grasp_success',   # filled later by the post-Execute popup
]


# ── ROS node ──────────────────────────────────────────────────────────────────

class GuiNode(Node):
    def __init__(self):
        super().__init__('gui_node')

        ns = '/ur_suctionbot'
        self.compute    = self.create_client(ComputeSuction, f'{ns}/suction/compute')
        self.segment    = self.create_client(Segment,        f'{ns}/segmentation/segment')
        self.home       = self.create_client(Trigger,        f'{ns}/arm/go_home')
        self.clear_mask = self.create_client(Trigger,        f'{ns}/suction/clear_mask')
        self.grasp      = ActionClient(self, ExecuteGrasp,   f'{ns}/arm/execute_grasp')

        self._lock       = threading.Lock()
        self._last_color = None
        self._last_depth = None

        self.create_subscription(Image, f'{ns}/camera/color/image_raw', self._color_cb, 10)
        self.create_subscription(Image, f'{ns}/camera/depth/image_raw', self._depth_cb, 10)

    def _color_cb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        with self._lock:
            self._last_color = arr.copy()

    def _depth_cb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
        with self._lock:
            self._last_depth = arr.copy()

    def latest_frames(self):
        with self._lock:
            if self._last_color is None or self._last_depth is None:
                return None
            return self._last_color.copy(), self._last_depth.copy()

    def alive_nodes(self):
        present = {n for n, _ in self.get_node_names_and_namespaces()}
        return {name: name in present for name in TRACKED_NODES}


# ── GUI ───────────────────────────────────────────────────────────────────────

class SuctionGUI:
    def __init__(self, node: GuiNode):
        self.node = node
        self.root = tk.Tk()
        self.root.title('ur_suctionbot')
        self.root.resizable(False, False)
        pad = {'padx': 8, 'pady': 4}

        # ── Node status lights ────────────────────────────────────────────────
        status_frame = ttk.LabelFrame(self.root, text='Nodes')
        status_frame.pack(fill='x', **pad)
        self.lights = {}
        for i, name in enumerate(TRACKED_NODES):
            lbl = tk.Label(status_frame, text=f'\u25cf {name}',
                           font=('monospace', 10), fg=IDLE_COLOR)
            lbl.grid(row=i // 2, column=i % 2, sticky='w', padx=8, pady=1)
            self.lights[name] = lbl

        # ── Scoring method ────────────────────────────────────────────────────
        method_frame = ttk.LabelFrame(self.root, text='Scoring method')
        method_frame.pack(fill='x', **pad)
        self.method = tk.StringVar(value='knn')
        for m in ('knn', 'sobel', 'ransac'):
            ttk.Radiobutton(method_frame, text=m.upper(), variable=self.method,
                            value=m).pack(side='left', padx=8, pady=4)

        # ── Parameters ───────────────────────────────────────────────────────
        params = ttk.LabelFrame(self.root, text='Parameters')
        params.pack(fill='x', **pad)
        self.threshold = tk.DoubleVar(value=0.7)
        self.cup       = tk.DoubleVar(value=20.0)
        self.dry_run   = tk.BooleanVar(value=False)
        self.theta_max = tk.DoubleVar(value=15.0)
        self.band      = tk.DoubleVar(value=10.0)
        self.sigma_tol = tk.DoubleVar(value=0.35)

        rows = [
            ('Threshold (0-1)',     self.threshold, 0.0,  1.0,   0.05),
            ('Cup \u00f8 (mm)',     self.cup,       0.0,  100.0, 5.0),
            ('\u03b8_max (deg)',    self.theta_max, 0.0,  60.0,  1.0),
            ('Band (deg)',          self.band,      0.0,  30.0,  1.0),
            ('\u03c3_tol (0-0.5)',  self.sigma_tol, 0.01, 0.5,   0.01),
        ]
        for r, (label, var, lo, hi, inc) in enumerate(rows):
            ttk.Label(params, text=label).grid(row=r, column=0, sticky='w', padx=8, pady=2)
            ttk.Spinbox(params, from_=lo, to=hi, increment=inc,
                        textvariable=var, width=8).grid(row=r, column=1, padx=8, pady=2)

        # ── Logging ───────────────────────────────────────────────────────────
        logging = ttk.LabelFrame(self.root, text='Logging')
        logging.pack(fill='x', **pad)

        self.save_frame_enabled = tk.BooleanVar(value=False)
        self.csv_enabled        = tk.BooleanVar(value=False)
        self.log_dir            = tk.StringVar(value=os.path.expanduser('~/geosuctionbot_logs'))
        self.deformation        = tk.IntVar(value=1)
        self.experiment         = tk.StringVar(value='exp1')
        self.trial_id           = tk.StringVar(value='trial_001')
        self.trial_note         = tk.StringVar(value='')

        self._repeat_idx           = 0
        self._frame_id             = 0
        self._current_frame_stem   = None
        self._pending_success_row  = False

        # Segmentation cache (filled on each Segment)
        self._last_seg_mask    = None
        self._last_seg_boxes   = None
        self._last_vlm_ms      = None
        self._last_sam_ms      = None
        self._last_num_objects = None

        ttk.Checkbutton(logging, text='Save frame (RGB + depth + mask + bbox)',
                        variable=self.save_frame_enabled).grid(
                            row=0, column=0, columnspan=3, sticky='w', padx=8, pady=2)
        ttk.Checkbutton(logging, text='Append to CSV',
                        variable=self.csv_enabled).grid(
                            row=1, column=0, columnspan=3, sticky='w', padx=8, pady=2)

        ttk.Label(logging, text='Log dir').grid(row=2, column=0, sticky='w', padx=8)
        ttk.Entry(logging, textvariable=self.log_dir, width=30).grid(
            row=2, column=1, columnspan=2, sticky='ew', padx=8, pady=2)

        ttk.Label(logging,
                  text='Deformation  (1=pristine, 2=visible crease/dent, 3=severely crushed)').grid(
            row=3, column=0, columnspan=2, sticky='w', padx=8)
        ttk.Spinbox(logging, from_=1, to=3, increment=1,
                    textvariable=self.deformation, width=4).grid(
                        row=3, column=2, sticky='w', padx=8, pady=2)

        ttk.Label(logging, text='Trial ID').grid(row=4, column=0, sticky='w', padx=8)
        ttk.Entry(logging, textvariable=self.trial_id, width=16).grid(
            row=4, column=1, sticky='w', padx=8, pady=2)
        ttk.Button(logging, text='New trial',
                   command=self._new_trial).grid(row=4, column=2, sticky='w', padx=8, pady=2)

        ttk.Label(logging, text='Note').grid(row=5, column=0, sticky='w', padx=8)
        ttk.Entry(logging, textvariable=self.trial_note, width=30).grid(
            row=5, column=1, columnspan=2, sticky='ew', padx=8, pady=2)

        exp_row = ttk.Frame(logging)
        exp_row.grid(row=6, column=0, columnspan=3, sticky='w', padx=6, pady=2)
        ttk.Label(exp_row, text='Experiment').pack(side='left', padx=(2, 6))
        for e in ('exp1', 'exp2', 'exp3'):
            ttk.Radiobutton(exp_row, text=e, variable=self.experiment,
                            value=e).pack(side='left', padx=4)

        self.lbl_frame = tk.Label(logging, text='frame_id: 0   repeat: 0',
                                  font=('monospace', 9), fg='#555')
        self.lbl_frame.grid(row=7, column=0, columnspan=3, sticky='w', padx=8, pady=(2, 4))

        logging.columnconfigure(1, weight=1)

        # ── Actions ───────────────────────────────────────────────────────────
        actions = ttk.LabelFrame(self.root, text='Actions')
        actions.pack(fill='x', **pad)
        self.buttons = {}
        layout = [
            ('home',    'Go Home',       self.on_home,    0, 0, '#7a1f1f'),
            ('segment', 'Segment',       self.on_segment, 0, 1, None),
            ('compute', 'Compute',       self.on_compute, 1, 0, None),
            ('grasp',   'Execute Grasp', self.on_grasp,   1, 1, '#7a1f1f'),
        ]
        for key, text, cmd, r, c, color in layout:
            btn = tk.Button(actions, text=text, command=cmd, font=('sans', 10))
            if color:
                btn.config(bg=color, fg='white')
            btn.grid(row=r, column=c, sticky='ew', padx=4, pady=3)
            self.buttons[key] = btn

        self.auto_execute = tk.BooleanVar(value=False)
        self.auto_execute.trace_add('write', lambda *_: self._refresh_auto_label())

        auto = tk.Button(actions, text='', command=self.on_auto,
                         font=('sans', 10, 'bold'), bg='#9a5b00', fg='white')
        auto.grid(row=2, column=0, sticky='ew', padx=4, pady=(6, 3))
        self.buttons['auto'] = auto

        ttk.Checkbutton(actions, text='Execute',
                        variable=self.auto_execute).grid(
                            row=2, column=1, sticky='w', padx=8, pady=(6, 3))
        self._refresh_auto_label()

        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)

        # ── Last compute result ───────────────────────────────────────────────
        result = ttk.LabelFrame(self.root, text='Last result')
        result.pack(fill='x', **pad)
        self.lbl_score  = tk.Label(result, text='Score:  \u2014', font=('monospace', 10))
        self.lbl_method = tk.Label(result, text='Method: \u2014', font=('monospace', 10))
        self.lbl_score.pack(anchor='w', padx=8)
        self.lbl_method.pack(anchor='w', padx=8)

        self.statusbar = tk.Label(self.root, text='Ready', bd=1, relief='sunken', anchor='w')
        self.statusbar.pack(fill='x', side='bottom')

        self.poll_nodes()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def status(self, text):
        self.statusbar.config(text=text)

    def ui(self, fn, *args):
        self.root.after(0, fn, *args)

    def poll_nodes(self):
        for name, ok in self.node.alive_nodes().items():
            self.lights[name].config(fg=OK_COLOR if ok else DOWN_COLOR)
        self.root.after(1000, self.poll_nodes)

    def _busy(self, key, busy, text=None):
        self.buttons[key].config(state='disabled' if busy else 'normal')
        if text:
            self.status(text)

    def _set_buttons(self, state):
        for b in self.buttons.values():
            b.config(state=state)

    def _show_result(self, score, method):
        self.lbl_score.config(text=f'Score:  {score:.3f}')
        self.lbl_method.config(text=f'Method: {method}')

    def _update_frame_label(self):
        self.lbl_frame.config(
            text=f'frame_id: {self._frame_id}   repeat: {self._repeat_idx}')

    def _compute_request(self):
        req = ComputeSuction.Request()
        req.method          = self.method.get()
        req.threshold       = float(self.threshold.get())
        req.cup_diameter_mm = float(self.cup.get())
        req.theta_max_deg   = float(self.theta_max.get())
        req.band_deg        = float(self.band.get())
        req.sigma_tol       = float(self.sigma_tol.get())
        return req

    def _grasp_goal(self):
        goal           = ExecuteGrasp.Goal()
        goal.candidate = GraspCandidate()
        goal.dry_run   = bool(self.dry_run.get())
        return goal

    def _new_trial(self):
        current = self.trial_id.get().strip()
        try:
            prefix, num = current.rsplit('_', 1)
            nxt = f'{prefix}_{int(num) + 1:03d}'
        except (ValueError, IndexError):
            nxt = 'trial_001'
        self.trial_id.set(nxt)
        self.status(f'New trial: {nxt}')

    def _refresh_auto_label(self):
        if self.auto_execute.get():
            text = 'AUTO  \u00b7  segment \u2192 compute \u2192 grasp'
        else:
            text = 'AUTO  \u00b7  segment \u2192 compute'
        self.buttons['auto'].config(text=text)

    # ── Frame lifecycle ───────────────────────────────────────────────────────

    def _cache_seg_result(self, r):
        """Store segmentation outputs, then open a new frame."""
        try:
            m = r.mask
            if m.height > 0 and m.width > 0:
                self._last_seg_mask = np.frombuffer(
                    m.data, dtype=np.uint8).reshape(m.height, m.width).copy()
            else:
                self._last_seg_mask = None
            self._last_seg_boxes   = json.loads(r.boxes_json) if r.boxes_json else []
            self._last_vlm_ms      = float(r.vlm_time_ms)
            self._last_sam_ms      = float(r.sam_time_ms)
            self._last_num_objects = int(r.num_objects)
        except Exception as e:
            self.node.get_logger().warn(f'Seg cache failed: {e}')
        self._begin_new_frame()

    def _begin_new_frame(self):
        """Increment frame_id, reset repeat counter, and (if enabled) save the
        frame files once. All subsequent Compute rows reference this frame."""
        self._frame_id  += 1
        self._repeat_idx = 0
        self._current_frame_stem = (
            f'frame_{self._frame_id:04d}_' + time.strftime('%Y%m%d_%H%M%S'))
        self._update_frame_label()

        if not self.save_frame_enabled.get():
            return

        frames_dir = os.path.join(self.log_dir.get(), 'frames')
        os.makedirs(frames_dir, exist_ok=True)
        frames = self.node.latest_frames()
        if frames is None:
            self.status('Frame save skipped: no RGB/depth received yet')
            return
        color, depth = frames
        stem = self._current_frame_stem
        cv2.imwrite(os.path.join(frames_dir, f'{stem}_rgb.png'),
                    cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(frames_dir, f'{stem}_depth.png'), depth)  # 16-bit PNG
        if self._last_seg_mask is not None:
            cv2.imwrite(os.path.join(frames_dir, f'{stem}_mask.png'), self._last_seg_mask)
        if self._last_seg_boxes is not None:
            with open(os.path.join(frames_dir, f'{stem}_bbox.json'), 'w') as f:
                json.dump(self._last_seg_boxes, f, indent=2)

    # ── CSV ───────────────────────────────────────────────────────────────────

    def _handle_logging(self, compute_resp, best):
        if not self.csv_enabled.get():
            return
        if self._current_frame_stem is None:
            # Compute pressed without a prior Segment this session — make a stem.
            self._begin_new_frame()

        self._repeat_idx += 1
        self._update_frame_label()

        csv_path = os.path.join(self.log_dir.get(), 'runs.csv')
        os.makedirs(self.log_dir.get(), exist_ok=True)
        new_file = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='') as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(CSV_HEADER)
            p   = best.pose.pose.position
            vlm = self._last_vlm_ms or 0.0
            sam = self._last_sam_ms or 0.0
            scr = float(compute_resp.scoring_time_ms)
            w.writerow([
                self.experiment.get(),
                time.strftime('%Y-%m-%dT%H:%M:%S'),
                self.trial_id.get().strip(),
                self._frame_id,
                self._repeat_idx,
                self.trial_note.get().strip(),
                self._current_frame_stem,
                best.method,
                int(self.deformation.get()),
                f'{vlm:.2f}', f'{sam:.2f}', f'{scr:.2f}', f'{(vlm+sam+scr):.2f}',
                f'{p.x:.6f}', f'{p.y:.6f}', f'{p.z:.6f}',
                f'{best.score:.4f}',
                int(self._last_num_objects or 0),
                '',
            ])
        self._pending_success_row = True
        self.status(
            f'Logged  trial={self.trial_id.get()} frame={self._frame_id} '
            f'repeat={self._repeat_idx} method={best.method}')

    # ── Grasp success popup ───────────────────────────────────────────────────

    def _ask_and_record_success(self):
        if not self._pending_success_row:
            return
        ans = messagebox.askyesnocancel(
            'Grasp outcome',
            'Did the suction grasp succeed?\n\n'
            'Yes = success   |   No = failure   |   Cancel = leave empty')
        self._pending_success_row = False
        if ans is None:
            self.status('Grasp outcome skipped — row left empty')
            return
        if self._update_last_csv_success(bool(ans)):
            self.status(f'Logged grasp_success={int(ans)}')
        else:
            self.status('Could not update CSV (file or column missing)')

    def _update_last_csv_success(self, success: bool) -> bool:
        csv_path = os.path.join(self.log_dir.get(), 'runs.csv')
        if not os.path.exists(csv_path):
            return False
        with open(csv_path, 'r', newline='') as f:
            rows = list(csv.reader(f))
        if len(rows) < 2:
            return False
        try:
            col = rows[0].index('grasp_success')
        except ValueError:
            return False
        rows[-1][col] = '1' if success else '0'
        with open(csv_path, 'w', newline='') as f:
            csv.writer(f).writerows(rows)
        return True

    # ── Home ──────────────────────────────────────────────────────────────────

    def on_home(self):
        if not self.node.home.service_is_ready():
            self.status('Arm service not available')
            return
        self._busy('home', True, 'Moving to home...')
        fut = self.node.home.call_async(Trigger.Request())
        fut.add_done_callback(lambda f: self.ui(self._home_done, f))

    def _home_done(self, fut):
        try:
            self.status(f'Home: {fut.result().message}')
        except Exception as e:
            self.status(f'Home failed: {e}')
        finally:
            self._busy('home', False)

    # ── Segment ───────────────────────────────────────────────────────────────

    def on_segment(self):
        if not self.node.segment.service_is_ready():
            self.status('Segmentation service not available')
            return
        self._busy('segment', True, 'Segmenting...')
        req = Segment.Request()
        req.prompt = ''
        fut = self.node.segment.call_async(req)
        fut.add_done_callback(lambda f: self.ui(self._segment_done, f))

    def _segment_done(self, fut):
        try:
            r = fut.result()
            if r.success:
                self._cache_seg_result(r)
                self.status(
                    f'Segmented (frame {self._frame_id}): {r.message}  '
                    f'vlm={r.vlm_time_ms:.0f}ms  sam={r.sam_time_ms:.0f}ms')
            else:
                self.status(f'Segment error: {r.message}')
        except Exception as e:
            self.status(f'Segment failed: {e}')
        finally:
            self._busy('segment', False)

    # ── Compute ───────────────────────────────────────────────────────────────

    def on_compute(self):
        if not self.node.compute.service_is_ready():
            self.status('Suction service not available')
            return
        self._busy('compute', True, 'Computing...')
        fut = self.node.compute.call_async(self._compute_request())
        fut.add_done_callback(lambda f: self.ui(self._compute_done, f))

    def _compute_done(self, fut):
        try:
            r = fut.result()
            if r.success:
                self._show_result(r.best_candidate.score, r.best_candidate.method)
                self._handle_logging(r, r.best_candidate)
                self.status(f'Done  scoring={r.scoring_time_ms:.0f}ms')
            else:
                self.status(f'Error: {r.message}')
        except Exception as e:
            self.status(f'Compute failed: {e}')
        finally:
            self._busy('compute', False)

    # ── Grasp (action) ────────────────────────────────────────────────────────

    def on_grasp(self):
        if not self.node.grasp.wait_for_server(timeout_sec=1.0):
            self.status('Arm action server not available')
            return
        self._busy('grasp', True, 'Executing grasp...')
        send = self.node.grasp.send_goal_async(
            self._grasp_goal(), feedback_callback=self._grasp_feedback)
        send.add_done_callback(self._grasp_accepted)

    def _grasp_accepted(self, fut):
        handle = fut.result()
        if not handle.accepted:
            self.ui(self.status, 'Grasp rejected (already executing?)')
            self.ui(self._busy, 'grasp', False)
            return
        handle.get_result_async().add_done_callback(
            lambda f: self.ui(self._grasp_done, f))

    def _grasp_feedback(self, msg):
        fb = msg.feedback
        self.ui(self.status, f'{fb.phase} [{fb.progress * 100:.0f}%]')

    def _grasp_done(self, fut):
        try:
            r = fut.result().result
            self.status(f'Grasp: {r.message} [{r.execution_time_sec:.1f}s]')
        except Exception as e:
            self.status(f'Grasp failed: {e}')
        finally:
            self._busy('grasp', False)
            self._ask_and_record_success()

    # ── AUTO pipeline ─────────────────────────────────────────────────────────

    def on_auto(self):
        if any(str(b['state']) == 'disabled' for b in self.buttons.values()):
            self.status('Busy \u2014 wait for the current action to finish')
            return
        self._set_buttons('disabled')
        self._auto_steps = [
            ('segment', self._auto_segment),
            ('compute', self._auto_compute),
        ]
        if self.auto_execute.get():
            self._auto_steps.append(('execute grasp', self._auto_grasp))
        self._begin_step(0)

    def _begin_step(self, i):
        label, step = self._auto_steps[i]
        self.status(f'Auto {i + 1}/{len(self._auto_steps)}: {label}...')
        step(lambda ok, msg='': self.ui(self._auto_advance, i, ok, msg))

    def _auto_advance(self, i, ok, msg):
        if not ok:
            self.status(f'Auto stopped at "{self._auto_steps[i][0]}": {msg}')
            self._set_buttons('normal')
            return
        if i + 1 >= len(self._auto_steps):
            self.status(f'Auto complete: {msg}' if msg else 'Auto complete')
            self._set_buttons('normal')
            return
        self.root.after(800, lambda: self._begin_step(i + 1))

    def _auto_segment(self, done):
        if not self.node.segment.service_is_ready():
            return done(False, 'segmentation service not available')
        req = Segment.Request()
        req.prompt = ''

        def cb(f):
            try:
                r = f.result()
                if r.success:
                    self.ui(self._cache_seg_result, r)
                    self.ui(self.status,
                            f'Segmented: {r.message}  '
                            f'vlm={r.vlm_time_ms:.0f}ms  sam={r.sam_time_ms:.0f}ms')
                done(r.success, r.message)
            except Exception as e:
                done(False, str(e))

        if self.node.clear_mask.service_is_ready():
            self.node.clear_mask.call_async(Trigger.Request())
        self.node.segment.call_async(req).add_done_callback(cb)

    def _auto_compute(self, done):
        if not self.node.compute.service_is_ready():
            return done(False, 'suction service not available')

        def cb(f):
            try:
                r = f.result()
                if r.success:
                    self.ui(self._show_result, r.best_candidate.score, r.best_candidate.method)
                    self.ui(self._handle_logging, r, r.best_candidate)
                done(r.success, r.message)
            except Exception as e:
                done(False, str(e))

        self.node.compute.call_async(self._compute_request()).add_done_callback(cb)

    def _auto_grasp(self, done):
        if not self.node.grasp.wait_for_server(timeout_sec=1.0):
            return done(False, 'arm action server not available')

        def accepted(f):
            handle = f.result()
            if not handle.accepted:
                self.ui(self._ask_and_record_success)
                return done(False, 'rejected by arm node')

            def result_cb(rf):
                try:
                    r = rf.result().result
                    self.ui(self._ask_and_record_success)
                    done(r.success, f'{r.message} [{r.execution_time_sec:.1f}s]')
                except Exception as e:
                    self.ui(self._ask_and_record_success)
                    done(False, str(e))

            handle.get_result_async().add_done_callback(result_cb)

        self.node.grasp.send_goal_async(
            self._grasp_goal(),
            feedback_callback=self._grasp_feedback).add_done_callback(accepted)

    def run(self):
        self.root.mainloop()


def main(args=None):
    rclpy.init(args=args)
    node = GuiNode()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    try:
        SuctionGUI(node).run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
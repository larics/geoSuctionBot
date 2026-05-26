#!/usr/bin/env python3
"""Operator GUI for the suction pipeline.

Drives the camera, segmentation, suction-scoring and arm nodes over their
services/action. Run with:  ros2 run ur_suctionbot gui_node.py
"""

import threading
import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_srvs.srv import Trigger

from ur_suctionbot.srv import ComputeSuction, Segment
from ur_suctionbot.action import ExecuteGrasp
from ur_suctionbot.msg import GraspCandidate


TRACKED_NODES = ('camera_node', 'segmentation_node', 'suction_node', 'arm_node')

OK_COLOR = '#00cc44'
DOWN_COLOR = '#cc2200'
IDLE_COLOR = 'gray'


class GuiNode(Node):
    def __init__(self):
        super().__init__('gui_node')

        ns = '/ur_suctionbot'
        self.compute = self.create_client(ComputeSuction, f'{ns}/suction/compute')
        self.segment = self.create_client(Segment, f'{ns}/segmentation/segment')
        self.home = self.create_client(Trigger, f'{ns}/arm/go_home')
        self.clear_mask = self.create_client(Trigger, f'{ns}/suction/clear_mask')
        self.grasp = ActionClient(self, ExecuteGrasp, f'{ns}/arm/execute_grasp')

    def alive_nodes(self):
        present = {n for n, _ in self.get_node_names_and_namespaces()}
        return {name: name in present for name in TRACKED_NODES}


class SuctionGUI:
    def __init__(self, node: GuiNode):
        self.node = node
        self.root = tk.Tk()
        self.root.title('ur_suctionbot')
        self.root.resizable(False, False)
        pad = {'padx': 8, 'pady': 4}

        # Status lights
        status = ttk.LabelFrame(self.root, text='Nodes')
        status.pack(fill='x', **pad)
        self.lights = {}
        for i, name in enumerate(TRACKED_NODES):
            lbl = tk.Label(status, text=f'\u25cf {name}', font=('monospace', 10), fg=IDLE_COLOR)
            lbl.grid(row=i // 2, column=i % 2, sticky='w', padx=8, pady=1)
            self.lights[name] = lbl

        # Scoring method
        method = ttk.LabelFrame(self.root, text='Scoring method')
        method.pack(fill='x', **pad)
        self.method = tk.StringVar(value='knn')
        for m in ('knn', 'sobel', 'ransac'):
            ttk.Radiobutton(method, text=m.upper(), variable=self.method,
                            value=m).pack(side='left', padx=8, pady=4)

        # Parameters
        params = ttk.LabelFrame(self.root, text='Parameters')
        params.pack(fill='x', **pad)
        self.threshold = tk.DoubleVar(value=0.7)
        self.cup = tk.DoubleVar(value=20.0)
        self.dry_run = tk.BooleanVar(value=False)
        self.theta_max = tk.DoubleVar(value=15.0)
        self.band      = tk.DoubleVar(value=10.0)
        self.sigma_tol = tk.DoubleVar(value=0.35)
        ttk.Label(params, text='Threshold (0-1)').grid(row=0, column=0, sticky='w', padx=8, pady=2)
        ttk.Spinbox(params, from_=0.0, to=1.0, increment=0.05,
                    textvariable=self.threshold, width=8).grid(row=0, column=1, padx=8, pady=2)
        ttk.Label(params, text='Cup \u00f8 (mm)').grid(row=1, column=0, sticky='w', padx=8, pady=2)
        ttk.Spinbox(params, from_=0.0, to=100.0, increment=5.0,
                    textvariable=self.cup, width=8).grid(row=1, column=1, padx=8, pady=2)
        ttk.Label(params, text='θ_max (deg)').grid(row=2, column=0, sticky='w', padx=8, pady=2)
        ttk.Spinbox(params, from_=0.0, to=60.0, increment=1.0,
                    textvariable=self.theta_max, width=8).grid(row=2, column=1, padx=8, pady=2)

        ttk.Label(params, text='Band (deg)').grid(row=3, column=0, sticky='w', padx=8, pady=2)
        ttk.Spinbox(params, from_=0.0, to=30.0, increment=1.0,
                    textvariable=self.band, width=8).grid(row=3, column=1, padx=8, pady=2)

        ttk.Label(params, text='σ_tol (0-0.5)').grid(row=4, column=0, sticky='w', padx=8, pady=2)
        ttk.Spinbox(params, from_=0.01, to=0.5, increment=0.01,
                    textvariable=self.sigma_tol, width=8).grid(row=4, column=1, padx=8, pady=2)

        # Actions. Buttons that move the arm are tinted red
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

        auto = tk.Button(actions, text='AUTO  \u00b7  segment \u2192 compute \u2192 grasp',
                         command=self.on_auto, font=('sans', 10, 'bold'), bg='#9a5b00', fg='white')
        auto.grid(row=2, column=0, columnspan=2, sticky='ew', padx=4, pady=(6, 3))
        self.buttons['auto'] = auto
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)

        # Last compute result
        result = ttk.LabelFrame(self.root, text='Last result')
        result.pack(fill='x', **pad)
        self.lbl_score = tk.Label(result, text='Score:  \u2014', font=('monospace', 10))
        self.lbl_method = tk.Label(result, text='Method: \u2014', font=('monospace', 10))
        self.lbl_score.pack(anchor='w', padx=8)
        self.lbl_method.pack(anchor='w', padx=8)

        self.statusbar = tk.Label(self.root, text='Ready', bd=1, relief='sunken', anchor='w')
        self.statusbar.pack(fill='x', side='bottom')

        self.poll_nodes()

    # Helpers -----------------------------------------------------------------

    def status(self, text):
        self.statusbar.config(text=text)

    def ui(self, fn, *args):
        """Run a callback on the tk thread (futures fire on the ROS thread)."""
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

    def _compute_request(self):
        req = ComputeSuction.Request()
        req.method = self.method.get()
        req.threshold = float(self.threshold.get())
        req.cup_diameter_mm = float(self.cup.get())
        req.theta_max_deg = float(self.theta_max.get())
        req.band_deg = float(self.band.get())
        req.sigma_tol = float(self.sigma_tol.get())
        return req

    def _grasp_goal(self):
        goal = ExecuteGrasp.Goal()
        goal.candidate = GraspCandidate()  # arm node uses latest published best
        goal.dry_run = bool(self.dry_run.get())
        return goal

    # Home --------------------------------------------------------------------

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

    # Compute -----------------------------------------------------------------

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
                self.status('Done')
            else:
                self.status(f'Error: {r.message}')
        except Exception as e:
            self.status(f'Compute failed: {e}')
        finally:
            self._busy('compute', False)

    # Segment -----------------------------------------------------------------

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
            self.status(f'Segmented: {r.message}' if r.success else f'Segment error: {r.message}')
        except Exception as e:
            self.status(f'Segment failed: {e}')
        finally:
            self._busy('segment', False)

    # Grasp (action) ----------------------------------------------------------

    def on_grasp(self):
        if not self.node.grasp.wait_for_server(timeout_sec=1.0):
            self.status('Arm action server not available')
            return
        self._busy('grasp', True, 'Executing grasp...')
        send = self.node.grasp.send_goal_async(self._grasp_goal(),
                                               feedback_callback=self._grasp_feedback)
        send.add_done_callback(self._grasp_accepted)

    def _grasp_accepted(self, fut):
        handle = fut.result()
        if not handle.accepted:
            self.ui(self.status, 'Grasp rejected (already executing?)')
            self.ui(self._busy, 'grasp', False)
            return
        handle.get_result_async().add_done_callback(lambda f: self.ui(self._grasp_done, f))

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

    # Auto: run the full pipeline as one gated sequence -----------------------

    def on_auto(self):
        if any(str(b['state']) == 'disabled' for b in self.buttons.values()):
            self.status('Busy \u2014 wait for the current action to finish')
            return
        self._set_buttons('disabled')
        self._auto_steps = [
            ('segment',       self._auto_segment),
            ('compute',       self._auto_compute),
            ('execute grasp', self._auto_grasp),
        ]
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
                return done(False, 'rejected by arm node')

            def result_cb(rf):
                try:
                    r = rf.result().result
                    done(r.success, f'{r.message} [{r.execution_time_sec:.1f}s]')
                except Exception as e:
                    done(False, str(e))
            handle.get_result_async().add_done_callback(result_cb)

        self.node.grasp.send_goal_async(
            self._grasp_goal(), feedback_callback=self._grasp_feedback).add_done_callback(accepted)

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
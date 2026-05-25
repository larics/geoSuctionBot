#!/usr/bin/env python3
"""
arm_node — ROS2 (Jazzy) action server for suction grasp execution with UR10e.

Descent stop condition is selected automatically:
  • If force-torque data is arriving on FT_TOPIC -> stop on contact (|dFz| >= threshold).
  • Otherwise (e.g. mock hardware, no FT broadcaster) -> stop on EEF z reaching target.

Descent runs at constant commanded speed. Architecture:
  ServiceProxy — controller_manager / servo clients + TF buffer (own executor).
  MoveItProxy  — owns pymoveit2 exclusively (own executor).
  ArmNode      — action server + go_home service (MultiThreadedExecutor).
"""

import math
import time
import threading

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor

import tf2_ros
import tf2_geometry_msgs
from geometry_msgs.msg import PoseStamped, TwistStamped, WrenchStamped

from controller_manager_msgs.srv import SwitchController, ListControllers
from moveit_msgs.srv import ServoCommandType
from std_srvs.srv import Trigger

from ur_suctionbot.action import ExecuteGrasp
from ur_suctionbot.msg import GraspCandidateArray


# ── Robot constants ───────────────────────────────────────────────────────────
JOINT_NAMES = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint',      'wrist_2_joint',      'wrist_3_joint',
]
BASE_LINK   = 'base_link'
EEF_LINK    = 'suction_tcp'
GROUP_NAME  = 'ur_manipulator'
FLANGE_DOWN = [1.0, 0.0, 0.0, 0.0]      # xyzw, flange down
HOME_JOINTS = [1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]

DROPOFF_JOINTS = [math.radians(d) for d in (127, -112, 108, -85, -90, 37)]

HOVER_HEIGHT_DEFAULT  = 0.05    # m above grasp point
DESCENT_SPEED_DEFAULT = 0.2    # m/s constant
STOP_TOLERANCE        = 0.005   # m, position-stop band
DESCENT_TIMEOUT       = 10.0     # s hard cap
FT_CONTACT_FORCE_N    = 3.0     # dN, above baseline that declares contact

SERVO_PERIOD        = 0.01      # s, 50 Hz
TF_LOOKUP_TIMEOUT   = 0.05      # s
NONE_TOLERANCE      = 5         # consecutive TF Nones before abort
SERVO_SETTLE        = 0.15      # s after command-type switch
FT_BASELINE_SAMPLES = 20        # samples averaged at hover

CTRL_TRAJ       = 'scaled_joint_trajectory_controller'
CTRL_FORWARD    = 'forward_position_controller'
SERVO_JOINT_JOG = 0
SERVO_TWIST     = 1
FT_TOPIC        = '/force_torque_sensor_broadcaster/wrench'


def _poll_future(future, timeout):
    deadline = time.time() + timeout
    while not future.done() and time.time() < deadline:
        time.sleep(0.005)
    return future.done()


class ServiceProxy(Node):
    """controller_manager / servo service clients + TF buffer, own executor."""

    def __init__(self):
        super().__init__('arm_node_services')
        cbg = ReentrantCallbackGroup()
        self.switch_cli = self.create_client(
            SwitchController, '/controller_manager/switch_controller', callback_group=cbg)
        self.list_cli = self.create_client(
            ListControllers, '/controller_manager/list_controllers', callback_group=cbg)
        self.servo_cli = self.create_client(
            ServoCommandType, '/servo_node/switch_command_type', callback_group=cbg)
        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

    def lookup_base(self, source_frame, timeout_sec):
        try:
            return self.tf_buffer.lookup_transform(
                BASE_LINK, source_frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=timeout_sec))
        except Exception:
            return None

    def get_eef_z(self, timeout_sec=TF_LOOKUP_TIMEOUT):
        tr = self.lookup_base(EEF_LINK, timeout_sec)
        return tr.transform.translation.z if tr is not None else None

    def _call(self, client, request, name, timeout=5.0):
        if not client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error(f'{name} service unavailable')
            return None
        future = client.call_async(request)
        if not _poll_future(future, timeout):
            self.get_logger().error(f'{name} call timed out')
            return None
        return future.result()

    def get_active_controllers(self, timeout=3.0):
        res = self._call(self.list_cli, ListControllers.Request(), 'list_controllers', timeout)
        return None if res is None else {c.name for c in res.controller if c.state == 'active'}

    def switch(self, activate, deactivate, timeout=5.0):
        req = SwitchController.Request()
        req.activate_controllers   = activate
        req.deactivate_controllers = deactivate
        req.strictness    = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        req.timeout       = rclpy.duration.Duration(seconds=1.0).to_msg()
        return self._call(self.switch_cli, req, 'switch_controller', timeout)

    def set_servo_command_type(self, cmd_type, timeout=5.0):
        req = ServoCommandType.Request()
        req.command_type = cmd_type
        return self._call(self.servo_cli, req, 'servo switch_command_type', timeout)


class MoveItProxy(Node):
    """Owns pymoveit2, spun by its own executor."""

    def __init__(self):
        super().__init__('arm_node_moveit')
        self._cbg = ReentrantCallbackGroup()
        self._moveit2 = None
        self._ready = False

    def init_moveit(self):
        try:
            from pymoveit2 import MoveIt2
            self._moveit2 = MoveIt2(
                node=self, joint_names=JOINT_NAMES, base_link_name=BASE_LINK,
                end_effector_name=EEF_LINK, group_name=GROUP_NAME,
                callback_group=self._cbg, use_move_group_action=True)
            self._moveit2.allowed_planning_time = 5.0
            self._moveit2.num_planning_attempts = 10
            self._ready = True
            self.get_logger().info('pymoveit2 bound cleanly to MoveItProxy')
            return True
        except Exception as e:
            self.get_logger().error(f'MoveIt2 init failed: {e}')
            return False

    def _set_speed(self, speed):
        self._moveit2.max_velocity = self._moveit2.max_acceleration = speed

    def move_to_joints(self, joints, speed_scale=0.15):
        if not self._ready:
            return False
        self._set_speed(speed_scale)
        self._moveit2.move_to_configuration(joint_positions=joints)
        self._moveit2.wait_until_executed()
        return True

    def move_to_pose(self, position, quat, speed_scale=0.15):
        if not self._ready:
            return False
        self._set_speed(speed_scale)
        self._moveit2.move_to_pose(position=position, quat_xyzw=quat, cartesian=False)
        self._moveit2.wait_until_executed()
        return True


class ArmNode(Node):
    def __init__(self, svc: ServiceProxy, moveit: MoveItProxy):
        super().__init__('arm_node')
        self._svc = svc
        self._moveit = moveit

        self.declare_parameter('dry_run',                True)
        self.declare_parameter('hover_height',           HOVER_HEIGHT_DEFAULT)
        self.declare_parameter('descent_speed',          DESCENT_SPEED_DEFAULT)
        self.declare_parameter('between_grasps_wait',    1.0)
        self.declare_parameter('descent_timeout',        DESCENT_TIMEOUT)
        self.declare_parameter('stop_tolerance',         STOP_TOLERANCE)
        self.declare_parameter('trajectory_speed_scale', 0.25)
        self.declare_parameter('ft_contact_force_n',     FT_CONTACT_FORCE_N)

        cbg = ReentrantCallbackGroup()
        self._active = False
        self._candidates = None
        self._candidates_lock = threading.Lock()
        self._wrench_lock = threading.Lock()
        self._wrench_fz = None

        self._twist_pub = self.create_publisher(TwistStamped, '/servo_node/delta_twist_cmds', 10)
        self.create_subscription(GraspCandidateArray, '/ur_suctionbot/suction/candidates',
                                 self._candidates_cb, 5, callback_group=cbg)
        self.create_subscription(WrenchStamped, FT_TOPIC, self._wrench_cb, 10, callback_group=cbg)

        self._action_server = ActionServer(
            self, ExecuteGrasp, '/ur_suctionbot/arm/execute_grasp',
            execute_callback=self._execute_cb, goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb, callback_group=cbg)
        self.create_service(Trigger, '/ur_suctionbot/arm/go_home',
                            self._go_home_cb, callback_group=cbg)
        self.get_logger().info('Arm node ready')

    # ── Subscriptions ─────────────────────────────────────────────────────────

    def _candidates_cb(self, msg: GraspCandidateArray):
        with self._candidates_lock:
            self._candidates = list(msg.candidates)
        self.get_logger().info(f'Received {len(msg.candidates)} grasp candidate(s)')

    def _wrench_cb(self, msg: WrenchStamped):
        with self._wrench_lock:
            self._wrench_fz = msg.wrench.force.z

    def _ft_available(self):
        with self._wrench_lock:
            return self._wrench_fz is not None and not math.isnan(self._wrench_fz)

    def _get_fz(self):
        with self._wrench_lock:
            return self._wrench_fz

    # ── Action callbacks ──────────────────────────────────────────────────────

    def _goal_cb(self, goal):
        if self._active:
            self.get_logger().error('Rejecting goal — execution already active')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _cancel_cb(self, goal_handle):
        self.get_logger().info('Cancel requested')
        return CancelResponse.ACCEPT

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _transform_to_base(self, pose_stamped: PoseStamped) -> PoseStamped:
        tf = self._svc.lookup_base(pose_stamped.header.frame_id, 2.0)
        if tf is None:
            raise RuntimeError(f'TF lookup failed: base_link <- {pose_stamped.header.frame_id}')
        return tf2_geometry_msgs.do_transform_pose_stamped(pose_stamped, tf)

    def _switch_controllers(self, activate, deactivate) -> bool:
        active = self._svc.get_active_controllers()
        if active is not None:
            activate   = [c for c in activate   if c not in active]
            deactivate = [c for c in deactivate if c in active]
            if not activate and not deactivate:
                return True
        res = self._svc.switch(activate, deactivate)
        return res is not None and res.ok

    def _send_stop_twist(self, count=3):
        for _ in range(count):
            msg = TwistStamped()
            msg.header.stamp    = self.get_clock().now().to_msg()
            msg.header.frame_id = BASE_LINK
            self._twist_pub.publish(msg)
            time.sleep(SERVO_PERIOD)

    def _restore_traj_controller(self):
        try:
            self._send_stop_twist()
            self._svc.set_servo_command_type(SERVO_JOINT_JOG)
        except Exception:
            pass
        try:
            self._switch_controllers(activate=[CTRL_TRAJ], deactivate=[CTRL_FORWARD])
        except Exception:
            pass

    def _measure_ft_baseline(self):
        samples = []
        for _ in range(FT_BASELINE_SAMPLES):
            fz = self._get_fz()
            if fz is not None and not math.isnan(fz):
                samples.append(fz)
            time.sleep(0.01)
        baseline = sum(samples) / len(samples) if samples else 0.0
        self.get_logger().info(f'FT baseline Fz={baseline:.3f} N')
        return baseline

    # ── Go-home service ───────────────────────────────────────────────────────

    def _go_home_cb(self, request, response):
        if self._active:
            response.success, response.message = False, 'Arm busy'
            return response
        self._active = True
        traj_speed = self.get_parameter('trajectory_speed_scale').value
        try:
            self._switch_controllers(activate=[CTRL_TRAJ], deactivate=[CTRL_FORWARD])
            self.get_logger().info('Moving to home...')
            self._moveit.move_to_joints(HOME_JOINTS, speed_scale=traj_speed)
            response.success, response.message = True, 'At home position'
        except Exception as e:
            response.success, response.message = False, f'Go-home failed: {e}'
        finally:
            self._active = False
        return response

    # ── Descent (constant speed, auto stop condition) ──────────────────────────

    def _descend(self, gz, goal_handle) -> bool:
        speed     = abs(self.get_parameter('descent_speed').value)
        timeout   = self.get_parameter('descent_timeout').value
        stop_tol  = self.get_parameter('stop_tolerance').value
        ft_thresh = self.get_parameter('ft_contact_force_n').value

        use_ft   = self._ft_available()
        baseline = self._measure_ft_baseline() if use_ft else 0.0

        if not self._switch_controllers(activate=[CTRL_FORWARD], deactivate=[CTRL_TRAJ]):
            self.get_logger().error('Failed to activate forward controller')
            return False
        if self._svc.set_servo_command_type(SERVO_TWIST) is None:
            self.get_logger().error('Failed to set Servo command type to TWIST')
            self._restore_traj_controller()
            return False
        time.sleep(SERVO_SETTLE)

        mode = (f'ft (baseline={baseline:.2f}N, trigger=|dFz|>={ft_thresh:.1f}N)'
                if use_ft else f'position (target_z={gz:.4f}, tol={stop_tol*1000:.1f}mm)')
        self.get_logger().info(f'Descending [{mode}] v={speed:.3f}m/s timeout={timeout:.1f}s')

        t_start, last_log, none_count, reached, reason = time.time(), 0.0, 0, False, 'unknown'
        while True:
            if goal_handle.is_cancel_requested:
                reason = 'cancel requested'; break
            if time.time() - t_start > timeout:
                reason = 'timeout reached'; break

            z = self._svc.get_eef_z()
            if z is None:
                none_count += 1
                if none_count > NONE_TOLERANCE:
                    reason = 'consecutive TF lookups failed'; break
                time.sleep(SERVO_PERIOD)
                continue
            none_count = 0
            diff = z - gz

            if use_ft:
                fz = self._get_fz()
                if fz is not None and abs(fz - baseline) >= ft_thresh:
                    reached = True
                    reason = f'contact (|dFz|={abs(fz - baseline):.2f}N)'; break
            elif diff <= stop_tol:
                reached = True
                reason = 'position target reached'; break

            now = time.time()
            if now - last_log > 0.4:
                fz = self._get_fz()
                extra = f'  dFz={fz - baseline:+.2f}N' if use_ft and fz is not None else ''
                self.get_logger().info(f'  z={z:.4f}  diff={diff*1000:+.1f}mm  v={speed:.3f}m/s{extra}')
                last_log = now

            msg = TwistStamped()
            msg.header.stamp    = self.get_clock().now().to_msg()
            msg.header.frame_id = BASE_LINK
            msg.twist.linear.z  = -speed
            self._twist_pub.publish(msg)
            time.sleep(SERVO_PERIOD)

        self.get_logger().info(f'Descent stopped. Reason: {reason}')
        return reached

    def _ascend(self, target_z, goal_handle):
        """Servo straight up to target_z (TF-based). Assumes forward controller +
        TWIST already active from the descent. Constant speed, position stop."""
        speed   = abs(self.get_parameter('descent_speed').value)
        timeout = self.get_parameter('descent_timeout').value
        tol     = self.get_parameter('stop_tolerance').value

        self.get_logger().info(f'Ascending to hover z={target_z:.4f} v={speed:.3f}m/s')
        t_start, last_log, none_count = time.time(), 0.0, 0
        while True:
            if goal_handle.is_cancel_requested:
                self.get_logger().info('Ascent cancelled'); break
            if time.time() - t_start > timeout:
                self.get_logger().warn('Ascent timeout'); break

            z = self._svc.get_eef_z()
            if z is None:
                none_count += 1
                if none_count > NONE_TOLERANCE:
                    self.get_logger().error('Ascent: consecutive TF failures'); break
                time.sleep(SERVO_PERIOD)
                continue
            none_count = 0

            if z >= target_z - tol:
                self.get_logger().info(f'Hover height reached z={z:.4f}'); break

            now = time.time()
            if now - last_log > 0.4:
                self.get_logger().info(f'  z={z:.4f}  to_hover={(target_z-z)*1000:+.1f}mm')
                last_log = now

            msg = TwistStamped()
            msg.header.stamp    = self.get_clock().now().to_msg()
            msg.header.frame_id = BASE_LINK
            msg.twist.linear.z  = speed
            self._twist_pub.publish(msg)
            time.sleep(SERVO_PERIOD)

    # ── Single grasp ──────────────────────────────────────────────────────────

    def _execute_single(self, candidate, goal_handle, idx, total, feedback) -> bool:
        p = self._transform_to_base(candidate.pose).pose.position
        gx, gy, gz = p.x, p.y, p.z
        hover = self.get_parameter('hover_height').value
        traj_speed = self.get_parameter('trajectory_speed_scale').value
        self.get_logger().info(
            f'Grasp {idx+1}/{total}: ({gx:.3f}, {gy:.3f}, {gz:.3f}) score={candidate.score:.3f}')

        feedback.phase = f'homing [{idx+1}/{total}]'; goal_handle.publish_feedback(feedback)
        self._moveit.move_to_joints(HOME_JOINTS, speed_scale=traj_speed)
        if goal_handle.is_cancel_requested:
            return False

        feedback.phase = f'hovering [{idx+1}/{total}]'; goal_handle.publish_feedback(feedback)
        self._moveit.move_to_pose([gx, gy, gz + hover], FLANGE_DOWN, speed_scale=traj_speed)
        if goal_handle.is_cancel_requested:
            return False

        feedback.phase = f'descending [{idx+1}/{total}]'; goal_handle.publish_feedback(feedback)
        reached = self._descend(gz, goal_handle)

        # Servo back up to hover (still in TWIST mode), then hand back to trajectory.
        feedback.phase = f'ascending [{idx+1}/{total}]'; goal_handle.publish_feedback(feedback)
        self._ascend(gz + hover, goal_handle)
        self._restore_traj_controller()

        if reached:
            feedback.phase = f'dropoff [{idx+1}/{total}]'; goal_handle.publish_feedback(feedback)
            self._moveit.move_to_joints(DROPOFF_JOINTS, speed_scale=traj_speed)
            time.sleep(1.0)

        feedback.phase = f'returning [{idx+1}/{total}]'; goal_handle.publish_feedback(feedback)
        self._moveit.move_to_joints(HOME_JOINTS, speed_scale=traj_speed)
        return reached

    # ── Main action execute ───────────────────────────────────────────────────

    def _execute_cb(self, goal_handle):
        self._active = True
        self.get_logger().info('Action execution started')
        result, t0, feedback = ExecuteGrasp.Result(), time.time(), ExecuteGrasp.Feedback()
        try:
            self._switch_controllers(activate=[CTRL_TRAJ], deactivate=[CTRL_FORWARD])
            candidate = goal_handle.request.candidate
            with self._candidates_lock:
                cached = list(self._candidates) if self._candidates else None

            if cached is None and candidate.score == 0.0:
                result.success, result.message = False, 'No grasp candidates — run scoring first'
                goal_handle.abort()
                return result

            candidates = ([candidate] if candidate.score > 0.0
                          else sorted(cached, key=lambda c: c.score, reverse=True))
            self.get_logger().info(
                f'Executing {len(candidates)} grasp(s) dry_run={goal_handle.request.dry_run}')

            if goal_handle.request.dry_run:
                for i, c in enumerate(candidates):
                    p = self._transform_to_base(c.pose).pose.position
                    self.get_logger().info(
                        f'[DRY RUN] Grasp {i+1}: ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) score={c.score:.3f}')
                result.success = True
                result.message = f'Dry run: {len(candidates)} grasp(s) planned'
                result.execution_time_sec = time.time() - t0
                goal_handle.succeed()
                return result

            wait = self.get_parameter('between_grasps_wait').value
            success = 0
            for i, c in enumerate(candidates):
                if goal_handle.is_cancel_requested:
                    self.get_logger().info('Cancelled by user'); break
                if self._execute_single(c, goal_handle, i, len(candidates), feedback):
                    success += 1
                    feedback.progress = (i + 1) / len(candidates)
                    goal_handle.publish_feedback(feedback)
                    if i < len(candidates) - 1:
                        time.sleep(wait)
                else:
                    self.get_logger().warn(f'Grasp {i+1} failed or cancelled'); break

            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.success, result.message = False, f'Cancelled — {success}/{len(candidates)} grasps'
            else:
                goal_handle.succeed()
                result.success = success == len(candidates)
                result.message = f'Completed {success}/{len(candidates)} grasps'
            result.execution_time_sec = time.time() - t0

        except Exception as e:
            import traceback; traceback.print_exc()
            result.success, result.message = False, str(e)
            try: self._restore_traj_controller()
            except Exception: pass
            try: goal_handle.abort()
            except Exception: pass
        finally:
            self._active = False
        return result


def main(args=None):
    rclpy.init(args=args)

    svc = ServiceProxy()
    svc_executor = SingleThreadedExecutor()
    svc_executor.add_node(svc)
    threading.Thread(target=svc_executor.spin, daemon=True).start()

    moveit = MoveItProxy()
    moveit_executor = SingleThreadedExecutor()
    moveit_executor.add_node(moveit)
    threading.Thread(target=moveit_executor.spin, daemon=True).start()
    time.sleep(1.0)
    moveit.init_moveit()

    node = ArmNode(svc, moveit)
    main_executor = MultiThreadedExecutor(num_threads=4)
    main_executor.add_node(node)
    try:
        main_executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        main_executor.shutdown()
        svc_executor.shutdown()
        moveit_executor.shutdown()
        node.destroy_node()
        svc.destroy_node()
        moveit.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
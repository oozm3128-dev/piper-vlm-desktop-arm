#!/usr/bin/env python3
"""MoveIt2 Bridge Node - Final working version"""
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
import numpy as np
import time
import threading

from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose, PoseStamped, Quaternion
from std_msgs.msg import Bool, Header, String
from piper_msgs.msg import PosCmd
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    MotionPlanRequest, RobotState, Constraints,
    PositionConstraint, OrientationConstraint,
    BoundingVolume, PlanningOptions,
)
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
GRIPPER_JOINT = "joint7"
ARM_BASE_Z = 0.752  # MuJoCo arm base height (table top)


class MoveItBridgeNode(Node):
    def __init__(self):
        super().__init__("moveit_bridge")
        self.declare_parameter("planning_group", "arm")
        self.declare_parameter("planner_id", "RRTConnectkConfigDefault")
        self.declare_parameter("planning_time", 5.0)
        self.declare_parameter("execution_rate", 50.0)
        self.declare_parameter("max_velocity_scale", 0.3)

        self.planning_group = self.get_parameter("planning_group").value
        self.planner_id = self.get_parameter("planner_id").value
        self.planning_time = self.get_parameter("planning_time").value
        self.execution_rate = self.get_parameter("execution_rate").value
        self.max_vel_scale = self.get_parameter("max_velocity_scale").value

        self.current_joints = np.zeros(6)
        self.current_gripper = 0.0
        self.is_planning = False
        self.is_executing = False
        self._lock = threading.Lock()

        self._cb_group = ReentrantCallbackGroup()
        self._move_action_client = ActionClient(
            self, MoveGroup, "/move_action", callback_group=self._cb_group)

        self.create_subscription(PosCmd, "pos_cmd", self.pos_cmd_callback, 10,
                                  callback_group=self._cb_group)
        self.create_subscription(JointState, "joint_states_single",
                                  self.joint_state_callback, 10)

        self.joint_ctrl_pub = self.create_publisher(JointState, "joint_ctrl_single", 10)
        self.enable_pub = self.create_publisher(Bool, "enable_flag", 10)
        self.moveit_status_pub = self.create_publisher(String, "moveit_status", 10)

        self.get_logger().info("MoveIt Bridge node started!")
        self.get_logger().info(f"  Planning group: {self.planning_group}")
        self.get_logger().info(f"  Planning time: {self.planning_time}s")
        self.get_logger().info("  Waiting for move_group action server...")
        if self._move_action_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().info("  move_group connected!")
        else:
            self.get_logger().warn("  move_group NOT available!")

    def _publish_status(self, status):
        msg = String()
        msg.data = status
        self.moveit_status_pub.publish(msg)
        self.get_logger().info(f"[MoveIt2] {status}")

    def joint_state_callback(self, msg):
        name_map = {n: i for i, n in enumerate(msg.name)}
        for i, jn in enumerate(ARM_JOINTS):
            if jn in name_map:
                self.current_joints[i] = msg.position[name_map[jn]]
        if GRIPPER_JOINT in name_map:
            self.current_gripper = msg.position[name_map[GRIPPER_JOINT]]
        elif "gripper" in name_map:
            self.current_gripper = msg.position[name_map["gripper"]]

    def pos_cmd_callback(self, msg):
        if self.is_planning or self.is_executing:
            self._publish_status("BUSY")
            return
        # Small grace period to ensure previous EXECUTION_COMPLETE
        # has been delivered to subscribers before accepting new command
        time.sleep(0.1)
        with self._lock:
            if self.is_planning or self.is_executing:
                self._publish_status("BUSY")
                return
            self.is_planning = True
        self.get_logger().info(
            f"Planning to ({msg.x:.3f}, {msg.y:.3f}, {msg.z:.3f}) "
            f"RPY=({msg.roll:.2f}, {msg.pitch:.2f}, {msg.yaw:.2f})")
        thread = threading.Thread(target=self._plan_and_execute, args=(msg,), daemon=True)
        thread.start()

    def _plan_and_execute(self, pos_cmd):
        try:
            self._publish_status("PLANNING")
            goal = self._build_move_goal(pos_cmd)

            # Send goal - poll (not spin_until_future_complete)
            send_future = self._move_action_client.send_goal_async(goal)
            send_timeout = self.planning_time + 5.0
            send_start = time.time()
            while not send_future.done() and time.time() - send_start < send_timeout:
                time.sleep(0.05)

            if not send_future.done():
                self._publish_status("PLAN_FAILED")
                return

            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                self._publish_status("PLAN_FAILED")
                return

            # Wait for result - poll
            result_future = goal_handle.get_result_async()
            result_timeout = 30.0
            result_start = time.time()
            while not result_future.done() and time.time() - result_start < result_timeout:
                time.sleep(0.05)

            if not result_future.done():
                self._publish_status("PLAN_FAILED")
                return

            result = result_future.result()
            if result is None:
                self._publish_status("PLAN_FAILED")
                return

            error_code = result.result.error_code.val
            self.get_logger().info(f"MoveIt2 error_code: {error_code}")
            if error_code != 1:
                self.get_logger().error(f"Planning failed (error code: {error_code})")
                with self._lock:
                    self.is_planning = False
                    self.is_executing = False
                self._publish_status("PLAN_FAILED")
                return

            trajectory = result.result.planned_trajectory
            if not trajectory.joint_trajectory.points:
                self._publish_status("PLAN_FAILED")
                return

            self._publish_status("PLAN_SUCCESS")
            self.get_logger().info(
                f"Plan success! {len(trajectory.joint_trajectory.points)} waypoints")
            self._publish_status("EXECUTING")
            self._execute_trajectory(trajectory.joint_trajectory, pos_cmd.gripper)
            # Publish EXECUTION_COMPLETE first, then reset flags
            # This ensures skill_executor gets the signal before bridge
            # starts accepting new commands
            self._publish_status("EXECUTION_COMPLETE")
            with self._lock:
                self.is_planning = False
                self.is_executing = False

        except Exception as e:
            self.get_logger().error(f"Planning failed: {e}")
            with self._lock:
                self.is_planning = False
                self.is_executing = False
            self._publish_status("PLAN_FAILED")
        finally:
            with self._lock:
                self.is_planning = False
                self.is_executing = False

    def _build_move_goal(self, pos_cmd):
        """Build MoveGroup goal.

        URDF has world->base_link as identity (z=0).
        So base_link frame = world frame for position purposes.
        We subtract ARM_BASE_Z to convert MuJoCo world Z to base_link Z.
        """
        goal = MoveGroup.Goal()
        req = MotionPlanRequest()
        req.group_name = self.planning_group
        req.planner_id = self.planner_id
        req.num_planning_attempts = 5
        req.allowed_planning_time = self.planning_time
        req.max_velocity_scaling_factor = self.max_vel_scale
        req.max_acceleration_scaling_factor = 0.2

        start_state = RobotState()
        start_state.joint_state.name = ARM_JOINTS + [GRIPPER_JOINT]
        start_state.joint_state.position = list(self.current_joints) + [self.current_gripper]
        req.start_state = start_state

        constraints = Constraints()

        # Position constraint in base_link frame (same as world since identity TF)
        pos_constraint = PositionConstraint()
        pos_constraint.header.frame_id = "base_link"
        pos_constraint.link_name = "link6"
        bv = BoundingVolume()
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [0.01, 0.01, 0.01]
        bv.primitives = [primitive]
        from geometry_msgs.msg import Pose as GeoPose
        primitive_pose = GeoPose()
        # Convert MuJoCo world coords to base_link coords (subtract arm base height)
        primitive_pose.position.x = float(pos_cmd.x)
        primitive_pose.position.y = float(pos_cmd.y)
        primitive_pose.position.z = float(pos_cmd.z) - ARM_BASE_Z
        primitive_pose.orientation.w = 1.0
        bv.primitive_poses = [primitive_pose]
        pos_constraint.constraint_region = bv
        pos_constraint.weight = 1.0
        constraints.position_constraints = [pos_constraint]

        # Very loose orientation constraint
        orient_constraint = OrientationConstraint()
        orient_constraint.header.frame_id = "base_link"
        orient_constraint.link_name = "link6"
        orient_constraint.orientation = self._rpy_to_quaternion(
            pos_cmd.roll, pos_cmd.pitch, pos_cmd.yaw)
        orient_constraint.absolute_x_axis_tolerance = 0.15
        orient_constraint.absolute_y_axis_tolerance = 0.15
        orient_constraint.absolute_z_axis_tolerance = 0.15
        orient_constraint.weight = 1.0
        constraints.orientation_constraints = [orient_constraint]

        req.goal_constraints = [constraints]
        goal.planning_options = PlanningOptions()
        goal.planning_options.plan_only = True  # Only plan, bridge executes on MuJoCo
        goal.planning_options.replan = False
        goal.request = req
        return goal

    def _execute_trajectory(self, trajectory, gripper_cmd):
        """Execute MoveIt2 trajectory on MuJoCo with proper time pacing.

        Uses point.time_from_start to publish each waypoint at the correct
        time, matching MoveIt2's planned trajectory timing. This is critical
        because MuJoCo position actuators need time to physically reach each
        target before the next command arrives.
        """
        self.is_executing = True
        points = trajectory.points
        joint_names = trajectory.joint_names
        name_to_idx = {n: i for i, n in enumerate(joint_names)}

        if gripper_cmd > 0:
            gripper_target = min(gripper_cmd / 80000.0 * 0.035, 0.035)
        elif gripper_cmd < 0:
            gripper_target = -1.0
        else:
            gripper_target = self.current_gripper

        # 时间拉伸：mujoco 位置执行器物理追踪跟不上 MoveIt2 计划时间表，
        # 按原始 time_from_start 发布 waypoint 会导致物理执行滞后、末端误差大。
        # 乘以 TIME_SCALE 让每个 waypoint 有更多物理时间。
        TIME_SCALE = 2.5
        self.get_logger().info(
            f"  Trajectory time scaled x{TIME_SCALE}")

        # Use real wall-clock time to pace waypoints according to time_from_start
        start_wall = time.time()
        total_pts = len(points)

        self.get_logger().info(
            f"  Trajectory: {total_pts} waypoints, "
            f"duration={points[-1].time_from_start.sec + points[-1].time_from_start.nanosec * 1e-9:.2f}s"
        )

        for i, point in enumerate(points):
            if not rclpy.ok():
                break

            # Calculate when this waypoint should be published
            target_t = (point.time_from_start.sec +
                        point.time_from_start.nanosec * 1e-9) * TIME_SCALE
            elapsed = time.time() - start_wall

            # Sleep until the correct time for this waypoint
            if target_t > elapsed:
                time.sleep(target_t - elapsed)

            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(ARM_JOINTS) + [GRIPPER_JOINT]
            positions = list(self.current_joints)
            for jn, idx in name_to_idx.items():
                if jn in ARM_JOINTS:
                    positions[ARM_JOINTS.index(jn)] = float(point.positions[idx])
            gripper_pos = gripper_target if gripper_target >= 0 else float(self.current_gripper)
            msg.position = positions + [gripper_pos]
            self.joint_ctrl_pub.publish(msg)

            if i % 10 == 0 or i == total_pts - 1:
                self.get_logger().info(
                    f"  Waypoint {i+1}/{total_pts} at t={target_t:.3f}s"
                )

        # Hold final position briefly to let actuators settle
        time.sleep(0.5)

        # 等待 mujoco 物理执行收敛到最终目标。
        # 位置执行器追踪有滞后：按计划时间表发完 waypoint 时关节可能未到位，
        # 若立即宣告完成，skill_executor 会在机械臂未到位时夹爪合拢 -> 抓空。
        # 用真实关节反馈（joint_states_single）判断收敛。
        try:
            final_pos = np.array([float(point.positions[name_to_idx[jn]])
                                  for jn in ARM_JOINTS])
        except Exception:
            final_pos = None
        settle_err = 1.0
        if final_pos is not None:
            settle_start = time.time()
            while time.time() - settle_start < 6.0:
                if not rclpy.ok():
                    break
                settle_err = float(np.max(
                    np.abs(np.array(self.current_joints) - final_pos)))
                if settle_err < 0.02:
                    break
                time.sleep(0.1)
            self.get_logger().info(
                f"  Settled: max_err={settle_err:.4f} rad "
                f"({time.time()-settle_start:.1f}s)")

        self.is_executing = False
        self.get_logger().info("Trajectory execution complete!")

    def _rpy_to_quaternion(self, roll, pitch, yaw):
        from scipy.spatial.transform import Rotation as R
        q = R.from_euler("xyz", [roll, pitch, yaw]).as_quat()
        quat = Quaternion()
        quat.x = float(q[0]); quat.y = float(q[1])
        quat.z = float(q[2]); quat.w = float(q[3])
        return quat


def main(args=None):
    rclpy.init(args=args)
    node = MoveItBridgeNode()
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        try: node.destroy_node()
        except: pass
        try:
            if rclpy.ok(): rclpy.shutdown()
        except: pass

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""MuJoCo Simulation ROS2 Node (MoveIt2-only + Cartesian IK fallback)

Provides ROS2 interface compatible with piper_ctrl_single_node,
with MuJoCo scene rendering and RGB-D image publishing.

Motion planning is handled by MoveIt2 via moveit_bridge_node.
If MoveIt2 fails, Cartesian IK fallback is available via /cartesian_cmd topic.

Topics:
  Publish:
    - /joint_states_single (JointState) - for VLM system (uses "gripper")
    - /joint_states (JointState) - for MoveIt2 (uses "joint7", "joint8")
    - /end_pose (Pose) - end effector pose (via MuJoCo FK)
    - /arm_status (PiperStatusMsg)
    - /camera/image_raw, /camera/depth, /camera/camera_info
    - /camera/viewer/image_raw
  Subscribe:
    - /joint_ctrl_single (JointState) - from moveit_bridge or skill_executor
    - /cartesian_cmd (Pose) - Cartesian target for IK fallback
    - /enable_flag (Bool)
"""
import os
# Force osmesa (software rendering) for offscreen rendering in WSLg.
# - egl: EGLError (EGL_NOT_INITIALIZED) in WSLg
# - glx: BadAccess (private resource denied) in WSLg
# - osmesa: Works! Pure software rendering, no GPU required.
# Must be set BEFORE importing mujoco.
os.environ.setdefault('MUJOCO_GL', 'osmesa')

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
import numpy as np
import mujoco
import time
import threading
import math

from sensor_msgs.msg import JointState, Image, CameraInfo
from geometry_msgs.msg import Pose, PoseStamped, PoseArray, TransformStamped
from tf2_ros import TransformBroadcaster
from std_msgs.msg import Bool, String
from piper_msgs.msg import PiperStatusMsg, PosCmd
from scipy.spatial.transform import Rotation as R

from piper_vlm_sim.scene_builder import SceneBuilder


def _slerp_rot(r0, r1, t):
    """Slerp between two Rotation objects"""
    q0 = r0.as_quat()
    q1 = r1.as_quat()
    return R.from_quat(_slerp_quat(q0, q1, t))


def _slerp_quat(q0, q1, t):
    """Simple quaternion slerp"""
    q0 = np.array(q0, float)
    q1 = np.array(q1, float)
    dot = np.clip(np.dot(q0, q1), -1.0, 1.0)
    if dot < 0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return q0 + t * (q1 - q0)
    theta_0 = np.arccos(dot)
    theta = theta_0 * t
    sin_theta = np.sin(theta)
    sin_theta_0 = np.sin(theta_0)
    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return s0 * q0 + s1 * q1


class MujocoSimNode(Node):
    """MuJoCo simulation node (MoveIt2 mode + Cartesian IK fallback)"""

    JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

    # Arm base height offset (arm is mounted on pedestal at table height)
    ARM_BASE_Z = 0.752

    def __init__(self):
        super().__init__("piper_mujoco_sim")

        # Parameters
        self.declare_parameter("use_viewer", True)
        self.declare_parameter("render_width", 640)
        self.declare_parameter("render_height", 480)
        self.declare_parameter("control_rate", 100.0)

        self.use_viewer = self.get_parameter("use_viewer").value
        self.render_width = self.get_parameter("render_width").value
        self.render_height = self.get_parameter("render_height").value
        control_rate = self.get_parameter("control_rate").value

        # Build scene
        self.get_logger().info("Building MuJoCo scene...")
        self.scene_builder = SceneBuilder()
        self.scene_path = self.scene_builder.create_scene_file()

        # Load model
        # 约束缓冲：XML 需含 <size njmax=...> 否则 nefc 分配过小，
        # 夹爪靠近物体接触激增时 mj_forward 崩溃 under-allocation。
        self.model = mujoco.MjModel.from_xml_path(self.scene_path)
        self.get_logger().info(f"[Sim] model.njmax={self.model.njmax} nconmax={self.model.nconmax}")
        self.data = mujoco.MjData(self.model)

        # Separate MjData for IK computation (doesn't affect simulation)
        self.ik_data = mujoco.MjData(self.model)

        # Get joint and actuator IDs
        self.joint_ids = {}
        self.actuator_ids = {}
        self.joint_dof_addrs = {}
        self.joint_qpos_addrs = {}
        for name in self.JOINT_NAMES + ["joint7", "joint8"]:
            try:
                jid = self.model.joint(name).id
                self.joint_ids[name] = jid
                self.joint_dof_addrs[name] = self.model.jnt_dofadr[jid]
                self.joint_qpos_addrs[name] = self.model.jnt_qposadr[jid]
            except:
                pass
            try:
                self.actuator_ids[name] = self.model.actuator(name).id
            except:
                pass

        # Get link6 body ID for FK (end effector position)
        self.link6_body_id = None
        try:
            self.link6_body_id = self.model.body("link6").id
        except:
            self.get_logger().warn("link6 body not found, end pose will be zero")

        # Set initial pose - arm reaching forward over the table
        # NOTE: gripper starts OPEN (joint7=0.06). If it starts closed,
        # the two finger meshes (link7/link8) overlap and produce huge
        # contact forces that lock the whole arm in place.
        initial_joints = np.array([0.0, 0.5, -1.0, 0.0, 0.0, 0.0])
        self.set_joint_positions(initial_joints)
        if "joint7" in self.joint_qpos_addrs:
            self.data.qpos[self.joint_qpos_addrs["joint7"]] = 0.06
        if "joint8" in self.joint_qpos_addrs:
            self.data.qpos[self.joint_qpos_addrs["joint8"]] = -0.06
        mujoco.mj_forward(self.model, self.data)

        # 关节限位表（用于 IK 平滑时 clamp，防止奇异解把机械臂甩到极端位置）
        self.joint_ranges = {}
        for name in self.JOINT_NAMES + ["joint7", "joint8"]:
            if name in self.joint_ids:
                self.joint_ranges[name] = self.model.jnt_range[self.joint_ids[name]].copy()
        # Joint targets (set by /joint_ctrl_single from MoveIt2 bridge)
        self.joint_targets = initial_joints.copy()
        self.gripper_target = 0.0
        self.gripper_target_raw = 0.0  # 未 clamp 的命令值（用于释放判定，区分异常值）
        self.enable_flag = True
        self.last_cmd_time = 0.0  # Track last external command time
        self.cmd_timeout = 10.0  # Allow long trajectories without timeout cutoff

        # IK smooth motion state
        self._ik_thread = None
        self._ik_stop = False

        # Set initial ctrl values so arm holds position at startup
        for i, name in enumerate(self.JOINT_NAMES):
            if name in self.actuator_ids:
                self.data.ctrl[self.actuator_ids[name]] = initial_joints[i]
        if "joint7" in self.actuator_ids:
            self.data.ctrl[self.actuator_ids["joint7"]] = 0.0
        if "joint8" in self.actuator_ids:
            self.data.ctrl[self.actuator_ids["joint8"]] = 0.0

        # Publishers
        self.joint_pub = self.create_publisher(JointState, "joint_states_single", 10)
        self.joint_states_std_pub = self.create_publisher(JointState, "joint_states", 10)
        self.joint_feedback_pub = self.create_publisher(JointState, "joint_states_feedback", 10)
        self.arm_status_pub = self.create_publisher(PiperStatusMsg, "arm_status", 10)
        self.end_pose_pub = self.create_publisher(Pose, "end_pose", 10)
        self.end_pose_stamped_pub = self.create_publisher(PoseStamped, "end_pose_stamped", 10)
        # 物体位置发布（供外部追踪/验证吸附）
        self.object_poses_pub = self.create_publisher(PoseArray, "object_poses", 10)
        # 抓取状态发布：附着物体名（空字符串 = 未抓着任何物体）
        self.grasp_state_pub = self.create_publisher(String, "grasp_state", 10)
        self.OBJECT_NAMES = ["bottle", "cup", "apple", "can", "book", "red_ball"]
        self.image_pub = self.create_publisher(Image, "camera/image_raw", 10)
        self.depth_pub = self.create_publisher(Image, "camera/depth", 10)
        self.grasp_mask_pub = self.create_publisher(Image, "camera/graspable_mask", 10)
        self.grasp_mask_pub = self.create_publisher(Image, "camera/graspable_mask", 10)
        self.camera_info_pub = self.create_publisher(CameraInfo, "camera/camera_info", 10)
        # Overhead camera publishers (for GUI dual-view)
        self.viewer_image_pub = self.create_publisher(Image, "camera/viewer/image_raw", 10)
        self.viewer_depth_pub = self.create_publisher(Image, "camera/viewer/depth", 10)
        self.ik_status_pub = self.create_publisher(String, "ik_status", 10)

        # Callback group for non-blocking subscribers
        self._cb_group = ReentrantCallbackGroup()

        # Subscribers (use reentrant group so IK callback doesn't block control loop)
        self.create_subscription(JointState, "joint_ctrl_single", self.joint_callback, 10,
                                  callback_group=self._cb_group)
        self.create_subscription(Pose, "cartesian_cmd", self.cartesian_cmd_callback, 10,
                                  callback_group=self._cb_group)
        self.create_subscription(Bool, "enable_flag", self.enable_callback, 10,
                                  callback_group=self._cb_group)

        # Service
        from piper_msgs.srv import Enable
        self.create_service(Enable, "enable_srv", self.handle_enable_service)

        # MuJoCo interactive viewer - DISABLED to prevent SIGSEGV in WSLg.
        # WSLg cannot handle GLFW (viewer) + EGL (Renderer) in the same process.
        # All visual output comes from offscreen Renderer in control panel.
        self.viewer = None
        self.get_logger().info(
            "Interactive viewer disabled (WSLg compatibility). "
            "Use control panel for visual feedback."
        )

        # Control loop
        self.timer = self.create_timer(1.0 / control_rate, self.control_loop)

        # Render loop (slower frequency)
        self.render_timer = self.create_timer(0.1, self.render_loop)
        self.tf_broadcaster = TransformBroadcaster(self)

        # Camera IDs - ee_camera (eye-in-hand) is primary render source
        self.ee_cam_id = None
        try:
            self.ee_cam_id = self.model.camera("ee_camera").id
        except:
            self.get_logger().warn("ee_camera not found in scene, falling back to overhead_camera")
        self.viewer_cam_id = None
        try:
            self.viewer_cam_id = self.model.camera("viewer_camera").id
        except:
            self.get_logger().warn("viewer_camera not found in scene")
        self.overhead_cam_id = None
        try:
            self.overhead_cam_id = self.model.camera("overhead_camera").id
        except:
            self.get_logger().warn("overhead_camera not found in scene")

        # 可抓取物体 geom id 集合（用于 segmentation mask，排除机械臂）
        GRASPABLE_GEOMS = {"bottle_body", "bottle_neck", "cup_body",
                           "apple_body", "can_body", "book_body",
                           "banana_body", "red_ball_body"}
        self.graspable_geom_ids = set()
        for i in range(self.model.ngeom):
            if self.model.geom(i).name in GRASPABLE_GEOMS:
                self.graspable_geom_ids.add(i)
        self.get_logger().info(
            f"[Sim] graspable geoms: {len(self.graspable_geom_ids)} -> "
            f"{[self.model.geom(i).name for i in sorted(self.graspable_geom_ids)]}")

        # --- Grasp attachment state (吸附抓取) ---
        # Physical gripping fails because the sliding gripper geometry pushes
        # objects away. We emulate a grasp: when the gripper closes near an
        # object, that object follows the end-effector (link6) frame.
        self.attached_body = None          # 被吸附的 body 名
        self.attached_joint_qpos = None    # freejoint qpos 起始地址
        self.attached_joint_dof = None     # freejoint dof 起始地址
        self.attach_rel_pos = None         # 相对 link6 的位置偏移
        self.attach_rel_quat = None        # 相对 link6 的四元数
        self.attach_grasp_radius = 0.12    # 吸附判定半径 (m)
        # 张开到该值释放。实测：抬起时接触力会把 joint7 从 0.028 撑到 0.04+，
        # 旧阈值 0.045 导致抓取成功抬起瞬间误释放（Grasp released）。
        # 提高到 0.052：仍低于完全张开 0.06，只有真正张开才释放。
        self.attach_release_gripper = 0.052
        # 释放冷却：释放后该时间内禁止重新吸附（pad 张开放下后仍压着
        # 物体，gripper<=0.035 会立即重新吸附 -> grasp_state 不更新 ->
        # skill_executor holding 不清 -> 后续 pick 被拦截）
        self._release_until = 0.0

        self.get_logger().info("MuJoCo sim node started (MoveIt2 mode + Cartesian IK fallback)!")

    def set_joint_positions(self, joints):
        for i, name in enumerate(self.JOINT_NAMES):
            if name in self.joint_ids:
                jid = self.joint_ids[name]
                qpos_addr = self.model.jnt_qposadr[jid]
                self.data.qpos[qpos_addr] = joints[i]

    def get_joint_positions(self):
        joints = np.zeros(6)
        for i, name in enumerate(self.JOINT_NAMES):
            if name in self.joint_ids:
                jid = self.joint_ids[name]
                qpos_addr = self.model.jnt_qposadr[jid]
                joints[i] = self.data.qpos[qpos_addr]
        return joints

    def get_gripper_position(self):
        if "joint7" in self.joint_ids:
            jid = self.joint_ids["joint7"]
            qpos_addr = self.model.jnt_qposadr[jid]
            return self.data.qpos[qpos_addr]
        return 0.0

    def get_end_effector_pose(self):
        """Get end effector pose using MuJoCo forward kinematics (data.xpos)"""
        if self.link6_body_id is not None:
            pos = self.data.xpos[self.link6_body_id].copy()
            # Get rotation matrix from MuJoCo (xmat is flattened 3x3)
            rot_mat = self.data.xmat[self.link6_body_id].reshape(3, 3)
            euler = R.from_matrix(rot_mat).as_euler("xyz")
            return pos, euler
        return np.zeros(3), np.zeros(3)

    def joint_callback(self, msg):
        """Joint control callback - receives commands from MoveIt2 bridge or skill_executor"""
        joint_map = {}
        for i, name in enumerate(msg.name):
            joint_map[name] = msg.position[i]

        for i, name in enumerate(self.JOINT_NAMES):
            if name in joint_map:
                self.joint_targets[i] = joint_map[name]

        if "joint7" in joint_map:
            raw = float(joint_map["joint7"])
            self.gripper_target_raw = raw
            # clip 到物理限位 [0, 0.06]：异常命令值（如 0.256）不直写执行器，
            # 否则夹爪猛张会把抓着/接触的物体弹飞（罐子飞出场景的根因）
            self.gripper_target = float(np.clip(raw, 0.0, 0.06))

        self.last_cmd_time = time.time()

    def _publish_ik_status(self, status):
        """Publish IK computation status for diagnostics"""
        msg = String()
        msg.data = status
        self.ik_status_pub.publish(msg)

    def cartesian_cmd_callback(self, msg):
        """Receive Cartesian target and compute IK using MuJoCo Jacobian.

        This is the fallback path when MoveIt2 planning fails.
        Runs IK in a background thread so the 100Hz control loop is not blocked.
        """
        target_pos = np.array([msg.position.x, msg.position.y, msg.position.z])
        target_quat = np.array([
            msg.orientation.x, msg.orientation.y,
            msg.orientation.z, msg.orientation.w
        ])

        self.get_logger().info(
            f"[IK] Cartesian target: pos=({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})"
        )

        # Stop any ongoing IK motion
        self._ik_stop = True
        if self._ik_thread is not None and self._ik_thread.is_alive():
            self._ik_thread.join(timeout=1.0)
        self._ik_stop = False

        # Run Cartesian-path IK in background thread (non-blocking)
        self._ik_thread = threading.Thread(
            target=self._ik_cartesian_path,
            args=(target_pos, target_quat),
            daemon=True
        )
        self._ik_thread.start()

    def _ik_and_move(self, target_pos, target_quat):
        """Compute IK and smoothly move to target (runs in background thread).

        This method runs outside the ROS executor, so the control_loop timer
        can continue firing at 100Hz while IK is being computed.
        """
        try:
            self.get_logger().info(
                f"[IK] Starting IK computation for target: "
                f"({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})"
            )
            self._publish_ik_status("IK_COMPUTING")

            # Compute IK (may take 1-3 seconds)
            target_joints = self._compute_ik(target_pos, target_quat)

            if target_joints is not None:
                self.get_logger().info(
                    f"[IK] Solution found: [{', '.join(f'{j:.3f}' for j in target_joints)}]"
                )
                self._publish_ik_status("IK_SOLVED")
                # Smoothly move to target
                self._smooth_move_to_joints(target_joints)
                self._publish_ik_status("IK_COMPLETE")
            else:
                self.get_logger().warn("[IK] Failed to converge to target position!")
                self._publish_ik_status("IK_FAILED")
        except Exception as e:
            self.get_logger().error(f"[IK] Thread crashed: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())
            self._publish_ik_status("IK_ERROR:" + str(e)[:50])

    def _ik_cartesian_path(self, target_pos, target_quat=None):
        """Cartesian-linear IK: interpolate position in a straight line,
        solving IK at each waypoint so the end-effector follows a straight
        path (vertical descent for grasping). Avoids joint-space arcs that
        sweep through objects. Runs in background thread.
        """
        try:
            self.get_logger().info(
                f"[IK] Cartesian path to target: "
                f"({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})"
            )
            if target_quat is not None:
                self.get_logger().info(
                    f"[IK] Target quat: ({target_quat[0]:.3f}, {target_quat[1]:.3f}, "
                    f"{target_quat[2]:.3f}, {target_quat[3]:.3f})")
            self._publish_ik_status("IK_COMPUTING")

            cur_pos = self.data.xpos[self.link6_body_id].copy()
            cur_mat = self.data.xmat[self.link6_body_id].reshape(3, 3)
            cur_rot = R.from_matrix(cur_mat)
            # 目标姿态：朝下（link6 局部 z 指向世界 -z）。若调用方传了姿态用其，
            # 否则用当前姿态（保持方向）。
            tgt_quat = [0.0, 1.0, 0.0, 0.0]  # rpy(0, pi, 0) -> 朝下
            if target_quat is not None:
                tgt_quat = list(target_quat)
            tgt_rot = R.from_quat(tgt_quat)

            dist = np.linalg.norm(target_pos - cur_pos)
            N = max(8, min(40, int(dist / 0.015)))  # ~15mm per step

            ok = True
            prev_joints = None
            # 当前关节作为初值
            try:
                prev_joints = np.array([self.data.qpos[self.joint_qpos_addrs[n]]
                                        for n in self.JOINT_NAMES])
            except Exception:
                prev_joints = None
            for i in range(1, N + 1):
                if self._ik_stop or not rclpy.ok():
                    ok = False
                    break
                alpha = i / N
                interp_pos = cur_pos + (target_pos - cur_pos) * alpha
                # 姿态从当前 slerp 到目标（保持朝下过渡）
                interp_rot = _slerp_rot(cur_rot, tgt_rot, alpha)
                interp_quat = interp_rot.as_quat()
                target_joints = self._compute_ik_weighted(
                    interp_pos, interp_quat, w_rot=0.3, q_init=prev_joints)
                if target_joints is None:
                    # 加权 IK 失败（姿态约束过强/初值不佳）：
                    # 先用 position-only IK 求粗解（纯位置，收敛更稳），
                    # 再以粗解为初值重试加权 IK 恢复姿态。
                    # 多初值：路径中间构型易陷局部极小，尝试
                    # [当前关节, home 关节, 当前+扰动] 多个猜测。
                    import copy as _copy
                    _home_q = np.array([0.0, 0.5, -1.0, 0.0, 0.0, 0.0])
                    _guesses = []
                    if prev_joints is not None:
                        _guesses.append(np.array(prev_joints))
                    _guesses.append(_home_q)
                    _rng2 = np.random.default_rng(11)
                    _base = np.array(prev_joints) if prev_joints is not None else _home_q
                    for _ in range(3):
                        _guesses.append(_base + _rng2.uniform(-0.4, 0.4, size=6))
                    coarse = None
                    for _g in _guesses:
                        coarse = self._compute_ik(interp_pos, None,
                                                  max_iters=2000, tol=0.005,
                                                  q_init=_g)
                        if coarse is not None:
                            break
                    if coarse is not None:
                        self.get_logger().warn(
                            f"[IK] Waypoint {i}/{N} weighted IK failed, "
                            f"recovering via position-only IK")
                        target_joints = self._compute_ik_weighted(
                            interp_pos, interp_quat, w_rot=0.3, q_init=coarse)
                if target_joints is None:
                    self.get_logger().warn(
                        f"[IK] Failed at waypoint {i}/{N} "
                        f"({interp_pos[0]:.3f},{interp_pos[1]:.3f},{interp_pos[2]:.3f})")
                    ok = False
                    break
                prev_joints = target_joints
                self._smooth_move_to_joints(target_joints, steps=25, dt=0.02)

            if ok:
                self.get_logger().info("[IK] Cartesian path complete!")
                self._publish_ik_status("IK_COMPLETE")
            else:
                self._publish_ik_status("IK_FAILED")
        except Exception as e:
            self.get_logger().error(f"[IK] Cartesian path crashed: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())
            self._publish_ik_status("IK_ERROR:" + str(e)[:50])
    def _compute_ik_weighted(self, target_pos, target_quat, w_rot=0.3,
                             max_iters=800, tol_p=0.003, tol_r=0.05,
                             q_init=None):
        """加权 IK：位置误差权重 1.0 + 姿态误差权重 w_rot。
        用于抓取笛卡尔路径，保证末端姿态（link6 朝下）在下降过程中稳定，
        避免位置-only IK 导致手指横向扫动撞飞物体。
        """
        if self.link6_body_id is None:
            return None
        ikd = self.ik_data
        ikd.qpos[:] = self.data.qpos[:]
        ikd.qvel[:] = self.data.qvel[:]
        if q_init is not None:
            # 从上一步 IK 解做初值，保证路径连续性（避免构型跳变）
            for i, name in enumerate(self.JOINT_NAMES):
                if name in self.joint_qpos_addrs:
                    ikd.qpos[self.joint_qpos_addrs[name]] = float(q_init[i])
        mujoco.mj_forward(self.model, ikd)

        arm_dof_addrs = []
        for name in self.JOINT_NAMES:
            if name in self.joint_dof_addrs:
                arm_dof_addrs.append(self.joint_dof_addrs[name])
        if len(arm_dof_addrs) != 6:
            return None

        try:
            target_rot = R.from_quat([
                target_quat[0], target_quat[1],
                target_quat[2], target_quat[3]
            ])
        except Exception:
            return None

        # 多初始猜测：路径连续性优先用 q_init，失败后扰动重试。
        # 关键：加入 home 姿态（已知收敛起点），中间构型陷局部极小时
        # 从 home 出发往往能直接收敛到目标（位置+姿态）。
        base_q = np.array([ikd.qpos[self.joint_qpos_addrs[n]] for n in self.JOINT_NAMES])
        guesses = [base_q.copy()]
        _rng = np.random.default_rng(7)
        for _ in range(3):
            guesses.append(base_q + _rng.uniform(-0.5, 0.5, size=6))
        guesses.append(np.array([0.0, 0.5, -1.0, 0.0, 0.0, 0.0]))

        for gi, guess in enumerate(guesses):
            for i, name in enumerate(self.JOINT_NAMES):
                qa = self.joint_qpos_addrs[name]
                lo, hi = self.model.jnt_range[self.model.joint(name).id]
                ikd.qpos[qa] = np.clip(float(guess[i]), lo + 1e-3, hi - 1e-3)
            mujoco.mj_forward(self.model, ikd)
            converged = False
            for it in range(max_iters):
                mujoco.mj_forward(self.model, ikd)
                cur_pos = ikd.xpos[self.link6_body_id].copy()
                err_p = target_pos - cur_pos
                cur_rot = R.from_matrix(ikd.xmat[self.link6_body_id].reshape(3, 3))
                err_r = (target_rot * cur_rot.inv()).as_rotvec()
                if np.linalg.norm(err_p) < tol_p and np.linalg.norm(err_r) < tol_r:
                    converged = True
                    break
                err = np.concatenate([err_p, w_rot * err_r])
                jacp = np.zeros((3, self.model.nv))
                jacr = np.zeros((3, self.model.nv))
                pt = np.ascontiguousarray(cur_pos)
                mujoco.mj_jac(self.model, ikd, jacp, jacr, pt, self.link6_body_id)
                J = np.vstack([jacp[:, arm_dof_addrs], w_rot * jacr[:, arm_dof_addrs]])
                lam = 0.03
                try:
                    dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), err)
                except Exception:
                    break
                for i, name in enumerate(self.JOINT_NAMES):
                    qa = self.joint_qpos_addrs[name]
                    qv = ikd.qpos[qa] + np.clip(dq[i], -0.06, 0.06)
                    lo, hi = self.model.jnt_range[self.model.joint(name).id]
                    ikd.qpos[qa] = np.clip(qv, lo + 1e-3, hi - 1e-3)
            if converged:
                # 最终验证
                mujoco.mj_forward(self.model, ikd)
                cur_pos = ikd.xpos[self.link6_body_id].copy()
                if np.linalg.norm(target_pos - cur_pos) < 0.01:
                    return np.array([ikd.qpos[self.joint_qpos_addrs[n]] for n in self.JOINT_NAMES])
        return None

    def _compute_ik(self, target_pos, target_quat=None, max_iters=500, tol=0.02,
                    q_init=None):
        """Compute inverse kinematics using MuJoCo Jacobian.

        Uses damped least squares (DLS) method with separate MjData
        so simulation is not affected.

        Args:
            target_pos: 3D target position in world frame
            target_quat: target orientation as [x, y, z, w] quaternion (optional)
            max_iters: maximum iterations
            tol: convergence tolerance in meters
            q_init: 初始关节猜测（None 用当前仿真状态）

        Returns:
            np.array of 6 joint angles, or None if failed
        """
        if self.link6_body_id is None:
            return None

        # Copy current simulation state to IK data
        self.ik_data.qpos[:] = self.data.qpos[:]
        self.ik_data.qvel[:] = self.data.qvel[:]
        # 初始猜测暂存，arm_qpos_addrs 计算完成后应用
        self._ik_q_init = list(q_init) if q_init is not None else None
        mujoco.mj_forward(self.model, self.ik_data)

        # Get DOF addresses for arm joints
        arm_dof_addrs = []
        arm_qpos_addrs = []
        for name in self.JOINT_NAMES:
            if name in self.joint_dof_addrs:
                arm_dof_addrs.append(self.joint_dof_addrs[name])
                arm_qpos_addrs.append(self.joint_qpos_addrs[name])

        if len(arm_dof_addrs) != 6:
            self.get_logger().warn(f"[IK] Expected 6 arm joints, found {len(arm_dof_addrs)}")
            return None

        # 应用初始猜测（若有）
        if getattr(self, "_ik_q_init", None) is not None:
            for j, qpos_addr in enumerate(arm_qpos_addrs):
                self.ik_data.qpos[qpos_addr] = float(self._ik_q_init[j])
            mujoco.mj_forward(self.model, self.ik_data)
            del self._ik_q_init

        # Position-only IK for stability and reliability.
        # Orientation constraints cause extreme joint values at workspace edges.
        # The gripper pointing direction is handled by the arm's natural
        # configuration when reaching to a target position.
        use_orientation = False

        for iteration in range(max_iters):
            # Forward kinematics on IK data
            mujoco.mj_forward(self.model, self.ik_data)

            # Current end-effector position
            current_pos = self.ik_data.xpos[self.link6_body_id].copy()

            # Position error
            pos_error = target_pos - current_pos

            # Check convergence
            pos_error_norm = np.linalg.norm(pos_error)
            if pos_error_norm < tol:
                self.get_logger().info(
                    f"[IK] Converged in {iteration+1} iterations, "
                    f"error={pos_error_norm:.6f}m "
                )
                # Extract joint positions from IK data
                joints = np.zeros(6)
                for j, qpos_addr in enumerate(arm_qpos_addrs):
                    joints[j] = self.ik_data.qpos[qpos_addr]
                return joints

            # Compute Jacobian at the end-effector position
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            # MuJoCo 3.x: mj_jac requires body ID parameter and contiguous point array
            point = np.ascontiguousarray(self.ik_data.xpos[self.link6_body_id])
            mujoco.mj_jac(
                self.model, self.ik_data,
                jacp, jacr,
                point,
                self.link6_body_id
            )

            # Extract arm joint columns
            arm_jacp = np.zeros((3, 6))
            arm_jacr = np.zeros((3, 6))
            for j, dof_addr in enumerate(arm_dof_addrs):
                arm_jacp[:, j] = jacp[:, dof_addr]
                arm_jacr[:, j] = jacr[:, dof_addr]

            if use_orientation:
                # Compute orientation error
                current_rot_mat = self.ik_data.xmat[self.link6_body_id].reshape(3, 3)
                current_rot = R.from_matrix(current_rot_mat)
                rel_rot = target_rot * current_rot.inv()
                rot_error = rel_rot.as_rotvec()

                # Stack position and rotation Jacobians
                J_full = np.vstack([arm_jacp, arm_jacr])  # 6x6
                error_full = np.concatenate([pos_error, rot_error])  # 6D

                # Damped least squares: delta_q = J^T (J J^T + λ²I)^{-1} error
                damping = 0.3  # Higher damping for stability
                jjt = J_full @ J_full.T + (damping ** 2) * np.eye(6)
                delta_q = J_full.T @ np.linalg.solve(jjt, error_full)
            else:
                # Position-only IK
                damping = 0.2  # Higher damping for position-only IK
                jjt = arm_jacp @ arm_jacp.T + (damping ** 2) * np.eye(3)
                delta_q = arm_jacp.T @ np.linalg.solve(jjt, pos_error)

            # Scale step for stability
            step_scale = min(0.5, 0.15 / max(np.linalg.norm(delta_q), 0.001))  # Smaller steps for stability
            delta_q = delta_q * step_scale

            # Apply delta to qpos
            for j, qpos_addr in enumerate(arm_qpos_addrs):
                self.ik_data.qpos[qpos_addr] += delta_q[j]

                # Clamp to joint limits
                jid = None
                for name, jid_val in self.joint_ids.items():
                    if name in self.JOINT_NAMES:
                        if self.joint_qpos_addrs.get(name) == qpos_addr:
                            jid = jid_val
                            break
                if jid is not None:
                    lo = self.model.jnt_range[jid][0]
                    hi = self.model.jnt_range[jid][1]
                    if lo < hi:  # Only clamp if limits are set
                        self.ik_data.qpos[qpos_addr] = max(
                            lo, min(hi, self.ik_data.qpos[qpos_addr])
                        )

        # Failed to converge (all guesses exhausted)
        final_pos = self.ik_data.xpos[self.link6_body_id].copy()
        final_error = np.linalg.norm(target_pos - final_pos)
        self.get_logger().warn(
            f"[IK] Did not converge after {len(guesses)} guesses x "
            f"{max_iters} iterations, final error={final_error:.4f}m"
        )

        # Return best effort solution if close enough
        if final_error < 0.1:
            joints = np.zeros(6)
            for j, qpos_addr in enumerate(arm_qpos_addrs):
                joints[j] = self.ik_data.qpos[qpos_addr]
            return joints

        return None

    def _smooth_move_to_joints(self, target_joints, steps=80, dt=0.025):
        """Smoothly interpolate joint targets from current to target.

        Uses ease-in-out interpolation to avoid sudden jumps.
        Runs in a background thread, updating self.joint_targets
        and self.last_cmd_time so the control loop picks them up.
        """
        start_joints = self.joint_targets.copy()
        start_gripper = self.gripper_target

        self.get_logger().info(
            f"[IK] Smooth move from [{', '.join(f'{j:.3f}' for j in start_joints)}] "
            f"to [{', '.join(f'{j:.3f}' for j in target_joints)}]"
        )

        for i in range(steps + 1):
            if self._ik_stop or not rclpy.ok():
                break

            alpha = i / steps
            # Smooth ease-in-out interpolation
            alpha_smooth = alpha * alpha * (3 - 2 * alpha)

            # Interpolate joint targets
            interp = (
                start_joints * (1 - alpha_smooth) + target_joints * alpha_smooth
            )
            # clamp 到关节限位：IK 奇异解/数值错误可能产生越界关节角，
            # 直接执行会把机械臂甩到极端位置（甩飞物体的根因之一）
            for _i, _name in enumerate(self.JOINT_NAMES):
                _rng = self.joint_ranges.get(_name)
                if _rng is not None and _rng[1] > _rng[0]:
                    interp[_i] = float(np.clip(interp[_i], _rng[0], _rng[1]))
            self.joint_targets = interp

            # Keep updating last_cmd_time so control loop stays in active mode
            self.last_cmd_time = time.time()

            time.sleep(dt)

        # Ensure final position is exact
        # NOTE: do NOT publish IK_COMPLETE here - it is per-waypoint progress.
        # The full cartesian path publishes IK_COMPLETE when all waypoints done.
        if not self._ik_stop:
            # 最终位置同样 clamp
            _final = target_joints.copy()
            for _i, _name in enumerate(self.JOINT_NAMES):
                _rng = self.joint_ranges.get(_name)
                if _rng is not None and _rng[1] > _rng[0]:
                    _final[_i] = float(np.clip(_final[_i], _rng[0], _rng[1]))
            self.joint_targets = _final
            self.last_cmd_time = time.time()
            self.get_logger().info("[IK] Smooth move complete!")

    def enable_callback(self, msg):
        self.enable_flag = msg.data
        self.get_logger().info(f"Enable flag: {self.enable_flag}")

    def handle_enable_service(self, req, resp):
        self.enable_flag = req.enable_request
        resp.enable_response = self.enable_flag
        return resp

    def control_loop(self):
        """Main control loop - apply joint targets and step physics

        When no external command has been received for cmd_timeout seconds,
        we do NOT write to data.ctrl. This allows the user to drag joints
        via the MuJoCo viewer's Control panel sliders.
        """
        cmd_age = time.time() - self.last_cmd_time

        if cmd_age <= self.cmd_timeout:
            # --- Active control mode: write our targets to ctrl ---
            for i, name in enumerate(self.JOINT_NAMES):
                if name in self.actuator_ids:
                    self.data.ctrl[self.actuator_ids[name]] = self.joint_targets[i]

            # Gripper control (joint7 active, joint8 mirrored)
            # clip 到 actuator 限位（joint7: [0, 0.075]），异常命令值不直写
            g_ctrl = float(np.clip(self.gripper_target, 0.0, 0.075))
            if "joint7" in self.actuator_ids:
                self.data.ctrl[self.actuator_ids["joint7"]] = g_ctrl
            if "joint8" in self.actuator_ids:
                self.data.ctrl[self.actuator_ids["joint8"]] = -g_ctrl
        # else: drag mode - don't touch data.ctrl, let viewer control it

        # Step simulation
        mujoco.mj_step(self.model, self.data)

        # Grasp attachment: keep attached object following the end-effector
        self._update_attachment()

        # 发布抓取状态（物理反馈，供 skill_executor 更新 holding）
        gs = String()
        gs.data = self.attached_body if self.attached_body is not None else ""
        self.grasp_state_pub.publish(gs)

        # Publish object poses for external monitoring
        self.publish_object_poses()

        # NOTE: viewer.sync() removed - was causing SIGSEGV at 100Hz in WSLg.
        # Visual feedback is via offscreen Renderer in render_loop (10Hz).

        # Publish states
        self.publish_joint_states()
        self.publish_end_pose()
        self.publish_arm_status()

    def render_loop(self):
        """Render loop - publish RGB-D images from both ee_camera and overhead_camera"""
        if not hasattr(self, "renderer"):
            self.renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )

        stamp = self.get_clock().now().to_msg()
        self._publish_camera_tf(stamp)

        # Render overhead_camera (fixed top-down, primary perception source).
        # ee_camera 视线在 home 姿态朝上（scene_builder quat 问题），
        # 看不到桌面物体，感知不可靠；overhead 固定朝下且无遮挡。
        cam_id_eff = self.overhead_cam_id if self.overhead_cam_id is not None else self.ee_cam_id
        if cam_id_eff is not None:
            self.renderer.update_scene(self.data, camera=cam_id_eff)
            ovh_rgb = self.renderer.render()
            self.renderer.enable_depth_rendering()
            ovh_depth = self.renderer.render()
            self.renderer.disable_depth_rendering()
            # mujoco.Renderer 深度输出即真实距离（米）：
            # 实测桌面 dep=0.448 vs 真实 0.45（误差<1%）。

            ovh_msg = Image()
            ovh_msg.header.stamp = stamp
            ovh_msg.header.frame_id = "overhead_camera"
            ovh_msg.height = self.render_height
            ovh_msg.width = self.render_width
            ovh_msg.encoding = "rgb8"
            ovh_msg.is_bigendian = 0
            ovh_msg.step = self.render_width * 3
            ovh_msg.data = ovh_rgb.tobytes()
            self.image_pub.publish(ovh_msg)

            ovh_depth_float = ovh_depth.astype(np.float32)
            ovh_depth_msg = Image()
            ovh_depth_msg.header.stamp = stamp
            ovh_depth_msg.header.frame_id = "overhead_camera"
            ovh_depth_msg.height = self.render_height
            ovh_depth_msg.width = self.render_width
            ovh_depth_msg.encoding = "32FC1"
            ovh_depth_msg.is_bigendian = 0
            ovh_depth_msg.step = self.render_width * 4
            ovh_depth_msg.data = ovh_depth_float.tobytes()
            self.depth_pub.publish(ovh_depth_msg)

            # Segmentation: 可抓取物体 mask（排除机械臂自身部件）
            if self.graspable_geom_ids:
                self.renderer.enable_segmentation_rendering()
                seg = self.renderer.render()
                self.renderer.disable_segmentation_rendering()
                geom_ids = seg[:, :, 0]  # (H,W) int32, geom index, -1=空
                mask = np.isin(geom_ids, list(self.graspable_geom_ids))
                mask_u8 = (mask.astype(np.uint8)) * 255
                mask_msg = Image()
                mask_msg.header.stamp = stamp
                mask_msg.header.frame_id = "overhead_camera"
                mask_msg.height = self.render_height
                mask_msg.width = self.render_width
                mask_msg.encoding = "mono8"
                mask_msg.is_bigendian = 0
                mask_msg.step = self.render_width
                mask_msg.data = mask_u8.tobytes()
                self.grasp_mask_pub.publish(mask_msg)

            self._publish_camera_info(stamp)

        # Render viewer_camera (MuJoCo default perspective)
        if self.viewer_cam_id is not None:
            self.renderer.update_scene(self.data, camera=self.viewer_cam_id)
            vw_rgb = self.renderer.render()

            vw_msg = Image()
            vw_msg.header.stamp = stamp
            vw_msg.header.frame_id = "viewer_camera"
            vw_msg.height = self.render_height
            vw_msg.width = self.render_width
            vw_msg.encoding = "rgb8"
            vw_msg.is_bigendian = 0
            vw_msg.step = self.render_width * 3
            vw_msg.data = vw_rgb.tobytes()
            self.viewer_image_pub.publish(vw_msg)

    def _publish_camera_tf(self, stamp):
        """Publish world -> link6 and world -> ee_camera transforms.
        Camera pose comes directly from MuJoCo global cam_xpos/cam_xmat.
        Used by perception node for depth deprojection to world frame."""
        try:
            # link6 transform
            l6_pos = self.data.xpos[self.link6_body_id]
            l6_mat = self.data.xmat[self.link6_body_id].reshape(3, 3)
            self._publish_tf(stamp, "world", "link6", l6_pos, l6_mat)

            # ee_camera transform (global camera pose from MuJoCo)
            if self.ee_cam_id is not None:
                cam_pos = self.data.cam_xpos[self.ee_cam_id]
                cam_mat = self.data.cam_xmat[self.ee_cam_id].reshape(3, 3)
                self._publish_tf(stamp, "world", "ee_camera", cam_pos, cam_mat)
            # overhead_camera transform (perception 主源)
            if self.overhead_cam_id is not None:
                cam_pos = self.data.cam_xpos[self.overhead_cam_id]
                cam_mat = self.data.cam_xmat[self.overhead_cam_id].reshape(3, 3)
                self._publish_tf(stamp, "world", "overhead_camera", cam_pos, cam_mat)
        except Exception as e:
            self.get_logger().debug(f"TF publish error: {e}")

    def _publish_tf(self, stamp, parent, child, pos, mat):
        """Publish a single transform"""
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = parent
        t.child_frame_id = child
        t.transform.translation.x = float(pos[0])
        t.transform.translation.y = float(pos[1])
        t.transform.translation.z = float(pos[2])
        quat = R.from_matrix(mat).as_quat()
        t.transform.rotation.x = float(quat[0])
        t.transform.rotation.y = float(quat[1])
        t.transform.rotation.z = float(quat[2])
        t.transform.rotation.w = float(quat[3])
        self.tf_broadcaster.sendTransform(t)

    def _publish_camera_info(self, stamp):
        """Publish camera intrinsics"""
        cam_info = CameraInfo()
        cam_info.header.stamp = stamp
        cam_info.header.frame_id = "overhead_camera"
        cam_info.height = self.render_height
        cam_info.width = self.render_width
        cam_info.distortion_model = "plumb_bob"

        # 感知主源是 overhead_camera（fovy=100°），不能用 ee_camera 的内参！
        # 之前用 ee_camera fovy=60° 计算 fx，导致像素->坐标换算偏小约 2 倍。
        cam_id_eff = self.overhead_cam_id if self.overhead_cam_id is not None else self.ee_cam_id
        try:
            cam_fovy = self.model.cam_fovy[cam_id_eff]
            if cam_fovy == 0:
                cam_fovy = 45.0
        except:
            cam_fovy = 45.0

        fy = self.render_height / (2.0 * math.tan(math.radians(cam_fovy) / 2.0))
        fx = fy
        cx = self.render_width / 2.0
        cy = self.render_height / 2.0

        cam_info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        cam_info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        cam_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        cam_info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

        self.camera_info_pub.publish(cam_info)

    def publish_joint_states(self):
        joints = self.get_joint_positions()
        gripper = self.get_gripper_position()

        # /joint_states_single (for VLM system, uses "gripper")
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.JOINT_NAMES + ["gripper"]
        msg.position = list(joints) + [gripper]
        self.joint_pub.publish(msg)
        self.joint_feedback_pub.publish(msg)

        # /joint_states (for MoveIt2, uses "joint7" and "joint8")
        msg_std = JointState()
        msg_std.header.stamp = msg.header.stamp
        msg_std.name = self.JOINT_NAMES + ["joint7", "joint8"]
        msg_std.position = list(joints) + [gripper, -gripper]
        self.joint_states_std_pub.publish(msg_std)

    def publish_end_pose(self):
        """Publish end effector pose using MuJoCo FK"""
        pos, euler = self.get_end_effector_pose()

        pose = Pose()
        pose.position.x = float(pos[0])
        pose.position.y = float(pos[1])
        pose.position.z = float(pos[2])
        quat = R.from_euler("xyz", euler).as_quat()
        pose.orientation.x = float(quat[0])
        pose.orientation.y = float(quat[1])
        pose.orientation.z = float(quat[2])
        pose.orientation.w = float(quat[3])
        self.end_pose_pub.publish(pose)

        ps = PoseStamped()
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose = pose
        self.end_pose_stamped_pub.publish(ps)

    def publish_arm_status(self):
        status = PiperStatusMsg()
        status.ctrl_mode = 2
        status.arm_status = 0
        self.arm_status_pub.publish(status)

    def _update_attachment(self):
        """接触驱动抓取：pad 真实接触物体后绑定携带。

        机制：
        1. 夹爪闭合 + link7_pad/link8_pad 与物体 geom 真实接触（物理验证）
        2. 接触成立后记录物体相对 link6 位姿，每步同步（稳定抬起/搬运）
        3. 夹爪张开时释放
        这不是任意吸附——必须 pad 真实压住物体才触发。
        """
        gripper = self.get_gripper_position()

        # 释放条件：仅当命令值处于合法张开窗口 [0.055, 0.065] 才释放。
        # 用未 clamp 的 raw 值判定，异常值（0.256 之类脏数据）不在窗口内，
        # 不会误触发释放；只有 skill_executor 显式张开（joint7=0.06）才释放。
        if self.attached_body is not None:
            raw = getattr(self, "gripper_target_raw", self.gripper_target)
            if 0.055 <= raw <= 0.065:
                self.get_logger().info(
                    f"Grasp released: {self.attached_body} "
                    f"(gripper_target={self.gripper_target:.4f} raw={raw:.4f})")
                self.attached_body = None
                self.attached_joint_qpos = None
                self.attached_joint_dof = None
                self.attach_rel_pos = None
                self.attach_rel_quat = None
                # 冷却 0.8s 禁止重新吸附（让机械臂抬离接触）
                self._release_until = time.monotonic() + 0.8
            else:
                self._sync_attached_to_link6()
            return

        # 吸附条件：夹爪闭合 + pad 与物体真实接触
        # 注：闭合目标 0.024，但 pad 压住瓶子后 joint7 会被撑到 0.024-0.028，
        # 所以阈值放宽到 0.035（张开 0.06 时才会释放）。
        if gripper > 0.035:
            return  # 夹爪未闭合
        # 释放冷却期内禁止重新吸附（pad 尚未移开接触）
        if time.monotonic() < self._release_until:
            return

        if self.link6_body_id is None:
            return

        # 收集 pad 与物体的接触对
        contact_map = {}  # obj_name -> 接触数量
        pad_geoms = set()
        for i in range(self.model.ngeom):
            gn = self.model.geom(i).name or ""
            if "pad" in gn:
                pad_geoms.add(i)
        obj_geoms = {}
        for obj_name in ["bottle", "cup", "apple", "can", "book", "red_ball"]:
            try:
                bid = self.model.body(obj_name).id
            except Exception:
                continue
            obj_geoms[obj_name] = set()
            for i in range(self.model.ngeom):
                if self.model.geom_bodyid[i] == bid:
                    obj_geoms[obj_name].add(i)

        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = c.geom1, c.geom2
            in_pad = g1 in pad_geoms or g2 in pad_geoms
            if not in_pad:
                continue
            for obj_name, gset in obj_geoms.items():
                if g1 in gset or g2 in gset:
                    contact_map[obj_name] = contact_map.get(obj_name, 0) + 1

        if not contact_map:
            return

        # 选择接触最多的物体吸附
        obj_name = max(contact_map, key=contact_map.get)
        try:
            bid = self.model.body(obj_name).id
        except Exception:
            return
        obj_pos = self.data.xpos[bid]
        # 物体必须在 link6 下方附近（防止误吸附远处物体）
        l6_pos = self.data.xpos[self.link6_body_id]
        dx = obj_pos[0] - l6_pos[0]
        dy = obj_pos[1] - l6_pos[1]
        dist = (dx*dx + dy*dy) ** 0.5
        dz = l6_pos[2] - obj_pos[2]
        if dist > 0.15 or not (0.0 < dz < 0.35):
            return

        # 吸附！记录相对 link6 位姿
        rot_mat = self.data.xmat[self.link6_body_id].reshape(3, 3)
        l6_rot = R.from_matrix(rot_mat)
        rel_pos = l6_rot.inv().apply(obj_pos - l6_pos)
        qpos_adr = self.model.jnt_qposadr[self.model.joint(obj_name + "_joint").id]
        rel_quat = R.from_quat(self.data.qpos[qpos_adr + 3: qpos_adr + 7])
        self.attached_body = obj_name
        self.attached_joint_qpos = qpos_adr
        self.attached_joint_dof = self.model.jnt_dofadr[self.model.joint(obj_name + "_joint").id]
        self.attach_rel_pos = rel_pos
        self.attach_rel_quat = rel_quat
        self.get_logger().info(
            f"Grasp attached (contact): {obj_name} at "
            f"({obj_pos[0]:.3f},{obj_pos[1]:.3f},{obj_pos[2]:.3f}) "
            f"contacts={contact_map[obj_name]} gripper={gripper:.4f}")

        # 释放条件：夹爪张开
        if self.attached_body is not None:
            if gripper > self.attach_release_gripper:
                self.get_logger().info(f"Grasp released: {self.attached_body}")
                self.attached_body = None
                self.attached_joint_qpos = None
                self.attached_joint_dof = None
                self.attach_rel_pos = None
                self.attach_rel_quat = None
            else:
                # 保持吸附：物体跟随 link6
                self._sync_attached_to_link6()
            return

        # 吸附条件：夹爪闭合 + link6 在物体上方（水平距离小）
        # 用 link6 位置判定（不依赖指尖精确对准，因为指尖方向受 IK 构型影响）
        if gripper > 0.012:
            return  # 夹爪未闭合

        if self.link6_body_id is None:
            return
        l6_pos = self.data.xpos[self.link6_body_id].copy()

        # 遍历所有物体（freejoint），检查 link6 是否在物体上方附近
        for obj_name in ["bottle", "cup", "apple", "can", "book", "red_ball"]:
            try:
                bid = self.model.body(obj_name).id
            except Exception:
                continue
            obj_pos = self.data.xpos[bid]
            dx = obj_pos[0] - l6_pos[0]
            dy = obj_pos[1] - l6_pos[1]
            dist = (dx*dx + dy*dy) ** 0.5
            # link6 高于物体（末端在物体上方抓取）
            dz = l6_pos[2] - obj_pos[2]
            if dist < self.attach_grasp_radius and 0.0 < dz < 0.30:
                # 吸附！记录相对 link6 位姿
                rot_mat = self.data.xmat[self.link6_body_id].reshape(3, 3)
                l6_rot = R.from_matrix(rot_mat)
                rel_pos = l6_rot.inv().apply(obj_pos - l6_pos)
                qpos_adr = self.model.jnt_qposadr[self.model.joint(obj_name + "_joint").id]
                rel_quat = R.from_quat(self.data.qpos[qpos_adr + 3: qpos_adr + 7])
                self.attached_body = obj_name
                self.attached_joint_qpos = qpos_adr
                self.attached_joint_dof = self.model.jnt_dofadr[self.model.joint(obj_name + "_joint").id]
                self.attach_rel_pos = rel_pos
                self.attach_rel_quat = rel_quat
                self.get_logger().info(
                    f"Grasp attached: {obj_name} at ({obj_pos[0]:.3f},{obj_pos[1]:.3f},{obj_pos[2]:.3f}) "
                    f"dist={dist:.3f} dz={dz:.3f} gripper={gripper:.4f}")
                return

    def _find_body_id(self, name):
        """按名称查找 body id"""
        try:
            return self.model.body(name).id
        except Exception:
            return None

    def _sync_attached_to_link6(self):
        """把吸附物体同步到 link6 下方固定位置（抓取效果）

        瓶子跟随 link6：水平位置对齐 link6，z = link6.z - ATTACH_OFFSET。
        这样无论吸附判定时 link6 离物体多远，抬升时物体都稳定跟随。
        """
        if self.attached_body is None or self.attach_rel_pos is None:
            return
        try:
            l6_pos = self.data.xpos[self.link6_body_id]
            rot_mat = self.data.xmat[self.link6_body_id].reshape(3, 3)
            l6_rot = R.from_matrix(rot_mat)
            # 用接触时记录的真实相对位姿（物体保持接触时的姿态跟随）
            new_pos = l6_pos + l6_rot.apply(self.attach_rel_pos)
            new_rot = l6_rot * self.attach_rel_quat
            qpos = self.attached_joint_qpos
            self.data.qpos[qpos:qpos+3] = new_pos
            self.data.qpos[qpos+3:qpos+7] = new_rot.as_quat()
            if self.attached_joint_dof is not None:
                dof = self.attached_joint_dof
                self.data.qvel[dof:dof+6] = 0.0
            # 关键：写 qpos 后立即更新 xpos，否则发布的状态仍显示旧位置
            mujoco.mj_forward(self.model, self.data)
        except Exception as e:
            self.get_logger().error(f"Attachment sync error: {e}")

    def publish_object_poses(self):
        """发布所有物体的世界位置（用于外部验证吸附）"""
        pa = PoseArray()
        pa.header.stamp = self.get_clock().now().to_msg()
        pa.header.frame_id = "world"
        for name in self.OBJECT_NAMES:
            try:
                bid = self.model.body(name).id
            except Exception:
                continue
            p = self.data.xpos[bid]
            pose = Pose()
            pose.position.x = float(p[0])
            pose.position.y = float(p[1])
            pose.position.z = float(p[2])
            pa.poses.append(pose)
        self.object_poses_pub.publish(pa)

    def destroy_node(self):
        self._ik_stop = True
        if self.viewer is not None:
            self.viewer.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MujocoSimNode()
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Spin error: {e}")
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()

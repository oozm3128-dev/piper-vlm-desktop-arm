#!/usr/bin/env python3
"""Skill Executor ROS2 Node

Receives VLM task plans and executes skills.
Uses /moveit_status for reliable MoveIt2 result detection.
"""
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
import numpy as np
import time
import math
import threading

from std_msgs.msg import Bool, String
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose, PoseStamped
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import CollisionObject, AttachedCollisionObject
from piper_msgs.msg import PosCmd
from piper_vlm_interfaces.msg import TaskPlan, TaskStep, DetectedObjects3D, SkillResult
from piper_vlm_executor.grasp_strategy import (
    DEFAULT_STRATEGY,
    approach_z_limit as _strat_approach_z_limit,
    clamp_lift_z as _strat_clamp_lift_z,
    grasp_link6_pose as _strat_grasp_link6_pose,
    pick_pitch as _strat_pick_pitch,
)
from piper_vlm_interfaces.srv import ExecuteSkill


class SkillExecutorNode(Node):
    # Gripper finger offset: distance from link6 (MoveIt2 planning target)
    # to the actual gripping point between fingers.
    # URDF joint7 origin: xyz="0 0 0.1358" rpy="1.5708 0 0"
    # When arm points down (pitch=pi), fingers are this far BELOW link6.
    # pad(link8) 相对 link6 的距离，来自 grasp_strategy 标定
    GRIPPER_FINGER_OFFSET = 0.1358
    # MuJoCo 机械臂底座高度（= 桌面高度）。MoveIt2 规划在 base_link 系
    # （URDF world=base_link 恒等），mujoco 世界 z = base_link z + ARM_BASE_Z。
    # 发布 collision_object 给 MoveIt2 时必须转换坐标系，否则碰撞盒位置错位不避障。
    ARM_BASE_Z = 0.752

    def __init__(self):
        super().__init__("skill_executor")
        self._cb_group = ReentrantCallbackGroup()

        self.latest_objects = None
        self.current_joints = np.zeros(6)
        self.current_gripper = 0.0
        self.current_pose = None
        self.is_executing = False
        self._exec_lock = threading.Lock()
        # 抓取保持状态：pick 成功后为 True，只有显式 place 才置 False。
        # 用于防止任务收尾/下一个任务的 open_gripper 步骤误释放已抓物体。
        self.holding_object = False
        # 抓取策略配置（真实模型标定参数，见 grasp_strategy 模块）
        self._strategy = DEFAULT_STRATEGY
        # 抓取前位置缓存 {object: (x, y, z)}：pick 成功时记录，
        # place"放回原位"优先使用（planner 对原位用抓取后感知坐标偏差 ~3cm）。
        self._pre_grasp_pos = {}
        # grasp_state 迟滞滤波：临界接触时 mujoco 检测在空/物体间抖动
        # （100Hz 发布），连续 5 帧一致才切换 holding，避免误报/误清。
        self._grasp_candidate = None
        self._grasp_candidate_count = 0

        # MoveIt2 status tracking
        self._moveit_status = ""
        self._moveit_event = threading.Event()

        self.declare_parameter("grasp_offset_z", 0.06)
        self.declare_parameter("grasp_height", 0.00)
        self.declare_parameter("execution_speed", 50)
        self.declare_parameter("moveit_timeout", 15.0)
        self.declare_parameter("use_moveit", True)
        self.declare_parameter("grasp_max_retries", 2)   # IK 抓取最大重试次数（不含首次）
        self.declare_parameter("grasp_retry_step", 0.005)  # 每次重试加深下降深度 (m)

        self.create_subscription(TaskPlan, "task_plan", self.task_plan_callback, 10,
                                  callback_group=self._cb_group)
        self.create_subscription(DetectedObjects3D, "detected_objects_3d",
                                  self.objects_callback, 10, callback_group=self._cb_group)
        self.create_subscription(JointState, "joint_states_single",
                                  self.joint_callback, 10, callback_group=self._cb_group)
        self.create_subscription(Pose, "end_pose", self.pose_callback, 10,
                                  callback_group=self._cb_group)
        self.create_subscription(String, "moveit_status",
                                  self.moveit_status_callback, 10,
                                  callback_group=self._cb_group)
        self.create_subscription(String, "ik_status",
                                  self.ik_status_callback, 10,
                                  callback_group=self._cb_group)
        self.create_subscription(String, "grasp_state",
                                  self.grasp_state_callback, 10,
                                  callback_group=self._cb_group)

        self._ik_status = ""
        self._ik_event = threading.Event()
        self.pos_cmd_pub = self.create_publisher(PosCmd, "pos_cmd", 10)
        self.cartesian_cmd_pub = self.create_publisher(Pose, "cartesian_cmd", 10)
        self.joint_ctrl_pub = self.create_publisher(JointState, "joint_ctrl_single", 10)
        self.enable_pub = self.create_publisher(Bool, "enable_flag", 10)
        self.result_pub = self.create_publisher(SkillResult, "skill_result", 10)
        self.replan_pub = self.create_publisher(String, "replan_request", 10)
        self.status_pub = self.create_publisher(String, "skill_status", 10)
        self.collision_pub = self.create_publisher(CollisionObject, "collision_object", 10)
        self.attached_collision_pub = self.create_publisher(
            AttachedCollisionObject, "attached_collision_object", 10)
        self.create_service(ExecuteSkill, "execute_skill", self.execute_skill_service)

        self.get_logger().info("Skill Executor started! (MoveIt2 status-based detection)")

    def objects_callback(self, msg):
        self.latest_objects = msg

    def joint_callback(self, msg):
        name_map = {n: i for i, n in enumerate(msg.name)}
        for i in range(6):
            jn = f"joint{i+1}"
            if jn in name_map:
                self.current_joints[i] = msg.position[name_map[jn]]
        if "joint7" in name_map:
            self.current_gripper = msg.position[name_map["joint7"]]
        elif "gripper" in name_map:
            self.current_gripper = msg.position[name_map["gripper"]]

    def pose_callback(self, msg):
        self.current_pose = msg

    def moveit_status_callback(self, msg):
        """Receive MoveIt2 planning/execution status"""
        self._moveit_status = msg.data
        self.get_logger().debug(f"[MoveIt2 Status RX] {msg.data}")
        # Only signal on terminal states (EXECUTION_COMPLETE or PLAN_FAILED)
        if msg.data in ("EXECUTION_COMPLETE", "PLAN_FAILED"):
            self._moveit_event.set()

    def ik_status_callback(self, msg):
        """Receive IK computation status"""
        self._ik_status = msg.data
        if msg.data in ("IK_COMPLETE", "IK_FAILED", "IK_ERROR"):
            self._ik_event.set()

    def grasp_state_callback(self, msg):
        """物理抓取反馈：mujoco 检测到 pad 接触并附着物体时更新 holding。
        加入迟滞滤波：状态需连续 5 帧（~50ms@100Hz）一致才切换，
        滤除临界接触时的抖动（attach lost / holding 快速交替）。"""
        held = msg.data.strip()
        current = self.holding_object if self.holding_object else ""
        if held == current:
            # 状态未变：重置候选，不切换
            self._grasp_candidate = None
            self._grasp_candidate_count = 0
            return
        if held == self._grasp_candidate:
            self._grasp_candidate_count += 1
        else:
            self._grasp_candidate = held
            self._grasp_candidate_count = 1
        if self._grasp_candidate_count < 5:
            return  # 尚未稳定，继续累积连续帧
        # 连续 5 帧一致：确认切换
        if held and not self.holding_object:
            self.get_logger().info(f"[Grasp] Physically holding {held}")
        elif not held and self.holding_object:
            self.get_logger().warn(
                f"[Grasp] Physical attach lost for {self.holding_object}")
        self.holding_object = held if held else False
        self._grasp_candidate = None
        self._grasp_candidate_count = 0

    def _publish_status(self, status_msg):
        msg = String()
        msg.data = status_msg
        self.status_pub.publish(msg)
        self.get_logger().info(status_msg)

    def task_plan_callback(self, msg):
        with self._exec_lock:
            if self.is_executing:
                self.get_logger().warn("Already executing, skipping")
                return
            self.is_executing = True
        thread = threading.Thread(target=self._execute_task_plan, args=(msg,), daemon=True)
        thread.start()

    def _execute_task_plan(self, msg):
        try:
            # 任务开始时是否已抓着物体（用于 move/pick 拦截判断：
            # 新任务带物移动会扫桌撞飞其他物体；任务内 pick 后的抬升 move 合法）
            task_started_holding = self.holding_object
            self._publish_status(f"Starting task: {msg.plan_summary}")
            self._enable_arm(True)
            time.sleep(0.5)
            # 任务开始前发布所有抓取目标的 collision_object，
            # 让 MoveIt2 的接近/移动路径全程避障（防止轨迹扫过撞飞物体）
            for step in msg.steps:
                if step.skill == "pick":
                    self._publish_object_collision(
                        step.target_object, step.target_x, step.target_y, step.target_z)
            for i, step in enumerate(msg.steps):
                # 抓取保持：已抓着物体时，跳过 open_gripper 步骤（plan 的第一步
                # 通常是给空手准备的张开），防止误释放上一个任务抓的物体
                if step.skill == "open_gripper" and task_started_holding:
                    self._publish_status(
                        f"Step {i+1}/{len(msg.steps)}: open_gripper SKIPPED (holding)")
                    result = SkillResult()
                    result.success = True
                    result.message = "open_gripper skipped (holding object)"
                elif step.skill == "pick" and task_started_holding:
                    # 夹爪里已有物体不能 pick：若不拦，机械臂带已抓物体撞飞新目标
                    _held = self.holding_object
                    self._publish_status(
                        f"Step {i+1}/{len(msg.steps)}: pick SKIPPED (holding {_held}, place first)")
                    self.get_logger().warn(
                        f"Pick {step.target_object} skipped: holding {_held}, place first")
                    result = SkillResult()
                    result.success = False
                    result.message = f"pick skipped (holding {_held}, place first)"
                elif step.skill == "move" and task_started_holding:
                    # 任务开始时已抓着物体：move 会带着物体飞越桌面，MoveIt2 路径
                    # 扫过其他物体把它们撞飞（实测苹果被撞出场景）。必须拦截。
                    _held = self.holding_object
                    self._publish_status(
                        f"Step {i+1}/{len(msg.steps)}: move SKIPPED (holding {_held}, place first)")
                    self.get_logger().warn(
                        f"Move skipped: holding {_held}, place first")
                    result = SkillResult()
                    result.success = False
                    result.message = f"move skipped (holding {_held}, place first)"
                else:
                    self._publish_status(f"Step {i+1}/{len(msg.steps)}: {step.skill}")
                    result = self._execute_step(step)
                if not result.success:
                    self._publish_status(f"Step {i+1} FAILED: {result.message}")
                    self.replan_pub.publish(String(data=f"Step {i+1} failed: {result.message}"))
                    break
                time.sleep(0.3)
            if result.success:
                self._publish_status("Task completed!")
            else:
                self._publish_status(f"Task interrupted: {result.message}")
        except Exception as e:
            self.get_logger().error(f"Task error: {type(e).__name__}: {e}")
            self._publish_status("Task error")
        finally:
            with self._exec_lock:
                self.is_executing = False

    def _execute_step(self, step):
        result = SkillResult()
        result.skill_name = step.skill
        start_time = time.time()
        try:
            if step.skill == "pick":
                self._execute_pick(step)
            elif step.skill == "place":
                self._execute_place(step)
            elif step.skill == "move":
                self._execute_move(step)
            elif step.skill == "open_gripper":
                self._open_gripper()
            elif step.skill == "close_gripper":
                self._close_gripper()
            else:
                self.get_logger().warn(f"Unknown skill: {step.skill}")
            result.success = True
            result.message = f"{step.skill} executed successfully"
        except Exception as e:
            result.success = False
            self.get_logger().error(f"Step {step.skill} failed: {type(e).__name__}: {e}")
            result.message = "执行失败"
        result.execution_time = float(time.time() - start_time)
        self.result_pub.publish(result)
        return result

    def _pick_pitch(self, x):
        """按目标 x 距离自适应抓取俯仰角（委托 grasp_strategy）。"""
        pitch = _strat_pick_pitch(x, self._strategy)
        if x > self._strategy.pitch_warn_x:
            self.get_logger().warn(
                f"[Pick] x={x:.3f} beyond reachable domain "
                f"(>{self._strategy.pitch_warn_x:.2f}), "
                f"trying pitch={self._strategy.pitch_oblique_deg:.0f} deg anyway")
        return pitch

    def _approach_z_limit(self, x):
        """按 x 估算接近段可达 z 上限（委托 grasp_strategy）。"""
        return _strat_approach_z_limit(x, self._strategy)

    def _grasp_link6_pose(self, x, y, z_pad, pitch_g):
        """由 pad 目标世界坐标反推 link6 目标坐标（委托 grasp_strategy）。"""
        return _strat_grasp_link6_pose(x, y, z_pad, pitch_g, self._strategy)

    def _execute_pick(self, step):
        # 优先用 planner 计划的坐标（step.target_x/y/z）：
        # 来自 object_map 多视角扫描或真值表，误差 <5cm 且类别已修正。
        # 实时感知检测坐标在非正上方视角误差可达 7cm，会导致抓空，
        # 仅当 planner 未给出坐标时（target_x==0 且 target_z==0）才用感知。
        if (step.target_x == 0.0 and step.target_y == 0.0
                and step.target_z == 0.0):
            target = self._find_object(step.target_object)
            if target is not None:
                x, y, z = target.x, target.y, target.z
            else:
                self.get_logger().warn(
                    f"[Pick] No planner coords and object not found for "
                    f"{step.target_object}, aborting")
                return
        else:
            x, y, z = step.target_x, step.target_y, step.target_z
        grasp_offset = self.get_parameter("grasp_offset_z").value
        grasp_h = self.get_parameter("grasp_height").value
        max_retries = int(self.get_parameter("grasp_max_retries").value)
        retry_step = float(self.get_parameter("grasp_retry_step").value)
        # Add gripper finger offset: MoveIt2 plans for link6, but fingers are
        # GRIPPER_FINGER_OFFSET below link6. We need link6 to be higher so
        # fingers reach the bottle.
        finger_off = self.GRIPPER_FINGER_OFFSET

        # ===== 抓取重试循环 =====
        # 空抓原因：IK 直线下降的到达精度有波动（几 mm），pad 偶发未压住物体。
        # 每次重试把下降深度加深 retry_step，让 pad 更深入包住物体；
        # 同时以物理 attach 反馈（grasp_state -> holding）作为成功判定。
        grasp_ok = False
        for attempt in range(max_retries + 1):
            depth = grasp_h - attempt * retry_step  # 0: 物体中心，越深越深入
            self._publish_status(
                f"Grasp attempt {attempt+1}/{max_retries+1} (depth {depth:.3f})")
            self.get_logger().info(
                f"[Pick] Attempt {attempt+1}/{max_retries+1}: "
                f"target=({x:.3f},{y:.3f},{z:.3f}) depth={depth:.3f}")
            # 1. 张开（holding 保护已内建，此处 holding 应为 False）
            self._open_gripper()
            time.sleep(0.5)
            # 2. 移到物体上方 - 直线 IK（原 MoveIt2 规划在接近位偶发 99999：
            #    目标位姿接近碰撞盒+可达性边缘，OMPL 随机采样超时。
            #    改直线 IK 后精确逼近，与下降路径自然衔接）
            #    抓取角按 x 自适应：远端 (x>0.40) 垂直朝下 IK 无解，
            #    用 150-180° 插值（真实模型扫描结论）
            pitch_g = self._pick_pitch(x)
            if abs(pitch_g - math.pi) > 1e-6:
                self.get_logger().info(
                    f"[Pick] x={x:.3f} -> grasp pitch {math.degrees(pitch_g):.0f} deg")
            # 接近高度按 x clamp 到可达域：远端目标 z+0.06+0.1358 超可达
            # 上限，直线 IK 在起始段发散。接近点降下来后下降段自然衔接。
            appr_z = min(z + grasp_offset + finger_off,
                         self._approach_z_limit(x))
            if appr_z < z + grasp_offset + finger_off - 1e-6:
                self.get_logger().info(
                    f"[Pick] x={x:.3f} -> approach z clamped "
                    f"{z + grasp_offset + finger_off:.3f} -> {appr_z:.3f}")
            # 接近段：近处 (x<=0.40) 用直线 IK（稳定精确，罐子/杯子实测），
            # 远端 (x>0.40) 用 MoveIt2 关节空间规划绕路（直线走廊
            # z~1.2 不可达）。MoveIt2 失败自动 IK fallback。
            # 接近段统一 MoveIt2：home 构型末端 z=1.244 超可达域，
            # 直线 IK 到任何前伸点必经 z~1.2 走廊（不可达）——
            # 真实模型模拟 y=±0.15 都在 waypoint 6/27 失败。
            # MoveIt2 关节空间规划可绕路，失败自动 IK fallback。
            self._move_to_pose(x, y, appr_z, 0.0, pitch_g, 0.0)
            time.sleep(0.3)
            # 3. IK 直线下降（斜向，pad 沿 pitch_g 方向包住物体；
            #    短路径保持在可达域内，精确定位不扫物）
            #    pad 目标 = (x, y, z+depth)（物体处），
            #    link6 按 pitch 补偿（斜向 pad 有水平偏移 6.8cm）
            lx6, ly6, lz6 = self._grasp_link6_pose(x, y, z + depth, pitch_g)
            ok_down = self._move_to_pose_ik(lx6, ly6, lz6, 0.0, pitch_g, 0.0)
            if not ok_down:
                self._publish_status(
                    f"Attempt {attempt+1}: IK descent failed, retrying...")
                continue
            time.sleep(0.3)
            # 4. 闭合
            self._close_gripper()
            time.sleep(0.5)
            # 5. IK 直线抬升（复用抓取角，避免中途变姿态扫到物体）
            self._move_to_pose_ik(x, y, appr_z, 0.0, pitch_g, 0.0)
            time.sleep(0.5)  # 等物理 attach 反馈到达（grasp_state 100Hz）
            # 6. 物理确认：mujoco 检测到 pad 接触并附着
            if self.holding_object:
                grasp_ok = True
                break
            self._publish_status(
                f"Attempt {attempt+1}: grasp NOT confirmed, retrying "
                f"(depth next {depth - retry_step:.3f})")
            # 重试前抬升到更高安全高度（仍受可达域约束），
            # 避免下次下降起点太低扫到物体
            self._move_to_pose_ik(x, y, appr_z + 0.03, 0.0, pitch_g, 0.0)

        if grasp_ok:
            # 记录抓取前位置，供 place"放回原位"使用（planner 对原位
            # 用抓取后的感知坐标，偏差 ~3cm；pick 坐标误差 <5cm 更准）
            self._pre_grasp_pos[step.target_object] = (x, y, z)
            # 抓取成功：发布 attached object 到 MoveIt2
            self._publish_attached(step.target_object, x, y, z)
            self._publish_status(f"Holding {self.holding_object} (gripper locked)")
        else:
            # 全部重试失败（空抓）。holding 保持 False，后续步骤/任务的安全
            # 拦截逻辑不受影响；物体未被举起也不会飞出场景。
            self._publish_status(
                f"WARN: {step.target_object} grasp failed after "
                f"{max_retries + 1} attempts (empty grasp)")
            self.get_logger().warn(
                f"Grasp failed for {step.target_object} after "
                f"{max_retries + 1} attempts")

    def _execute_place(self, step):
        x, y, z = step.target_x, step.target_y, step.target_z
        # 优先使用抓取前缓存位置（"放回原位"场景）：planner 的 place
        # 目标若来自抓取后的感知检测，偏差可达 3cm；缓存是 pick 时的
        # 坐标（误差 <5cm）。仅当 planner 目标与缓存相近（<0.3m，
        # 即"原位"语义）时覆盖，避免误改用户指定的其他放置位置。
        cached = self._pre_grasp_pos.get(step.target_object)
        if cached is not None:
            px, py, pz = cached
            if abs(x - px) < 0.3 and abs(y - py) < 0.3:
                self.get_logger().info(
                    f"[Place] Using pre-grasp pos for {step.target_object}: "
                    f"({px:.3f}, {py:.3f}, {pz:.3f})")
                x, y, z = px, py, pz
        grasp_offset = self.get_parameter("grasp_offset_z").value
        finger_off = self.GRIPPER_FINGER_OFFSET
        self._move_to_pose(x, y, z + grasp_offset + finger_off, 0.0, math.pi, 0.0)
        time.sleep(0.3)
        self._move_to_pose(x, y, z + finger_off, 0.0, math.pi, 0.0)
        time.sleep(0.3)
        # 显式放置：解除保持状态，张开夹爪释放
        self.holding_object = False
        self._open_gripper()
        time.sleep(0.5)
        self._move_to_pose(x, y, z + grasp_offset + finger_off, 0.0, math.pi, 0.0)
        time.sleep(0.3)
        # 放置完成：从 MoveIt2 场景移除物体，并清除 pre-grasp 缓存
        # （物体已不在原位，旧缓存不再有效）
        self._remove_collision(step.target_object)
        self._pre_grasp_pos.pop(step.target_object, None)

    def _execute_move(self, step):
        if self.holding_object:
            # 抓着物体时用直线 IK：MoveIt2 对"起始构型含 attached 物体"
            # 的目标树采样偶发失败（99999）；直线 IK 稳定垂直运动，
            # 且避免带物飞越桌面扫到其他物体。
            # 目标 z 超过可达上限（当前抓手 + 0.05）时 clamp：
            # plan 给的抬升高度（如 1.052）带物体时 IK 无解，
            # 抓取/抬升已证明 0.938 可达。
            _tz = _strat_clamp_lift_z(step.target_z, self._strategy)
            if _tz < step.target_z - 1e-6:
                self.get_logger().warn(
                    f"[Move] Clamp lift z {step.target_z:.3f} -> {_tz:.3f} "
                    f"(holding reachable limit)")
            self._move_to_pose_ik(step.target_x, step.target_y, _tz,
                                  step.target_roll, step.target_pitch,
                                  step.target_yaw)
        else:
            # 空手接近：MoveIt2 关节空间规划（可绕路穿过可达域）。
            # planner 给的 pitch=π 对远端 x 不可达（OMPL 采样 99999），
            # 改用自适应 pitch（真实模型扫描：x=0.52 需 150-160°）；
            # 目标 z 也 clamp 到可达上限。
            _pitch_g = self._pick_pitch(step.target_x)
            _appr_z = min(step.target_z, self._approach_z_limit(step.target_x))
            if abs(_pitch_g - math.pi) > 1e-6 or _appr_z < step.target_z - 1e-6:
                self.get_logger().info(
                    f"[Move] approach x={step.target_x:.3f} -> pitch "
                    f"{math.degrees(_pitch_g):.0f} deg, z {step.target_z:.3f} "
                    f"-> {_appr_z:.3f}")
            # 接近段统一 MoveIt2（近处也绕路，直线 IK 从 home 出发
            # 必经不可达走廊——真实模型模拟验证）
            self._move_to_pose(step.target_x, step.target_y, _appr_z,
                               step.target_roll, _pitch_g,
                               step.target_yaw)
        time.sleep(0.3)

    def _move_to_pose_ik(self, x, y, z, roll, pitch, yaw):
        """强制使用笛卡尔路径 IK（精确直线运动，用于抓取下降/抬起）。
        不走 MoveIt2（其关节空间轨迹不精确，可能扫过物体）。"""
        from geometry_msgs.msg import Pose as PoseMsg
        from scipy.spatial.transform import Rotation as R

        pose_msg = PoseMsg()
        pose_msg.position.x = float(x)
        pose_msg.position.y = float(y)
        pose_msg.position.z = float(z)
        quat = R.from_euler("xyz", [roll, pitch, yaw]).as_quat()
        pose_msg.orientation.x = float(quat[0])
        pose_msg.orientation.y = float(quat[1])
        pose_msg.orientation.z = float(quat[2])
        pose_msg.orientation.w = float(quat[3])

        self.get_logger().info(f"[IK-force] Target: ({x:.3f}, {y:.3f}, {z:.3f})")
        self._ik_event.clear()
        self._ik_status = ""  # 清空，避免 stale 状态
        self.cartesian_cmd_pub.publish(pose_msg)
        # 等待真正的 IK_COMPLETE。忽略 1s 内的 stale FAILED/COMPLETE
        # （来自上一条路径的残余事件）。
        ik_timeout = 30.0
        ik_start = time.time()
        while time.time() - ik_start < ik_timeout:
            if self._ik_event.wait(timeout=0.5):
                if self._ik_status == "IK_COMPLETE":
                    break
                if self._ik_status in ("IK_FAILED", "IK_ERROR") and \
                        time.time() - ik_start > 1.0:
                    break  # 真正的失败（非 stale）
                # stale 状态，清事件继续等
                self._ik_event.clear()
        if self._ik_status == "IK_COMPLETE":
            self.get_logger().info(f"[IK-force] Complete ({time.time()-ik_start:.1f}s)")
            time.sleep(0.3)
            return True
        else:
            self.get_logger().warn(f"[IK-force] Status={self._ik_status} ({time.time()-ik_start:.1f}s)")
            time.sleep(0.3)
            return False

    def _move_to_pose(self, x, y, z, roll, pitch, yaw):
        """Send pose command with BUSY retry, stale filtering, and settle delay.

        Stale EXECUTION_COMPLETE filtering: if EXECUTION_COMPLETE arrives
        within MIN_WAIT seconds of sending the command, it's likely from
        a previous trajectory. We ignore it and keep waiting.
        """
        MIN_WAIT = 2.0  # Minimum seconds before accepting EXECUTION_COMPLETE
        use_moveit = self.get_parameter("use_moveit").value
        moveit_timeout = self.get_parameter("moveit_timeout").value
        # 远端目标（x >= pitch_oblique_x）从 home 出发的 MoveIt2 轨迹
        # 执行耗时 ~13.5s（轨迹 ~7s + settle 6s），默认 15s 预算临界超时
        # （实测差 0.6s）误判 fallback。远端放宽到 20s 让执行正常完成。
        if x >= self._strategy.pitch_oblique_x:
            moveit_timeout = max(moveit_timeout, 20.0)

        if use_moveit:
            max_retries = 3
            for attempt in range(max_retries):
                # Clear stale state
                self._moveit_event.clear()
                self._moveit_status = ""

                cmd = PosCmd()
                cmd.x = float(x); cmd.y = float(y); cmd.z = float(z)
                cmd.roll = float(roll); cmd.pitch = float(pitch); cmd.yaw = float(yaw)
                cmd.gripper = 0.0
                self.pos_cmd_pub.publish(cmd)
                cmd_time = time.time()
                self.get_logger().info(
                    f"[MoveIt2] Target: ({x:.3f}, {y:.3f}, {z:.3f}) "
                    f"attempt {attempt+1}/{max_retries}")

                # Poll for status with stale EXECUTION_COMPLETE filtering
                accepted = False
                while True:
                    remaining = moveit_timeout - (time.time() - cmd_time)
                    if remaining <= 0:
                        self.get_logger().warn(
                            f"[MoveIt2] Timeout after {moveit_timeout}s")
                        self._publish_status(
                            "MoveIt2 timeout, using IK fallback...")
                        break  # Fall through to IK

                    # Wait in small increments to check for stale messages
                    if self._moveit_event.wait(timeout=0.5):
                        elapsed = time.time() - cmd_time
                        if self._moveit_status == "EXECUTION_COMPLETE":
                            if elapsed < MIN_WAIT:
                                # Stale EXECUTION_COMPLETE from previous trajectory
                                self.get_logger().warn(
                                    f"[MoveIt2] Stale EXECUTION_COMPLETE ignored "
                                    f"({elapsed:.1f}s < {MIN_WAIT}s)")
                                self._moveit_event.clear()
                                continue
                            else:
                                self.get_logger().info(
                                    f"[MoveIt2] Execution complete! ({elapsed:.1f}s)")
                                time.sleep(0.5)  # Let bridge settle
                                return
                        elif self._moveit_status == "PLAN_FAILED":
                            if elapsed < MIN_WAIT:
                                # Stale PLAN_FAILED, ignore
                                self.get_logger().warn(
                                    f"[MoveIt2] Stale PLAN_FAILED ignored")
                                self._moveit_event.clear()
                                continue
                            else:
                                self.get_logger().warn(
                                    "[MoveIt2] Planning failed, using IK fallback")
                                self._publish_status(
                                    "MoveIt2 failed, using IK fallback...")
                                break  # Fall through to IK
                        else:
                            self.get_logger().warn(
                                f"[MoveIt2] Unexpected: {self._moveit_status}")
                            break  # Fall through to IK
                    else:
                        # No event in 0.5s - check bridge state
                        elapsed = time.time() - cmd_time
                        if self._moveit_status in ("PLANNING", "PLAN_SUCCESS", "EXECUTING"):
                            if not accepted:
                                self.get_logger().info(
                                    f"[MoveIt2] Bridge accepted "
                                    f"(status={self._moveit_status})")
                                accepted = True
                        elif self._moveit_status == "BUSY" and not accepted:
                            # Bridge hasn't accepted our command yet
                            if elapsed > 3.0:
                                # Been waiting too long with BUSY
                                if attempt < max_retries - 1:
                                    self.get_logger().warn(
                                        "[MoveIt2] Bridge busy, retrying...")
                                    self._publish_status(
                                        "MoveIt2 busy, retrying...")
                                    time.sleep(1.0)
                                    break  # Break inner loop, retry outer
                                else:
                                    self.get_logger().warn(
                                        "[MoveIt2] Still busy, IK fallback")
                                    self._publish_status(
                                        "MoveIt2 busy, using IK fallback...")
                                    break  # Fall through to IK
                        elif self._moveit_status == "" and elapsed > 3.0:
                            # No response at all
                            if attempt < max_retries - 1:
                                self.get_logger().warn(
                                    "[MoveIt2] No response, retrying...")
                                time.sleep(1.0)
                                break  # Break inner loop, retry outer
                            else:
                                self.get_logger().warn(
                                    "[MoveIt2] No response, IK fallback")
                                self._publish_status(
                                    "MoveIt2 no response, using IK fallback...")
                                break  # Fall through to IK
                else:
                    continue  # inner while loop continued (stale filtered)
                # If we broke out of while loop (not via continue), check why
                if self._moveit_status == "BUSY" and attempt < max_retries - 1:
                    continue  # Retry outer loop
                elif self._moveit_status == "" and attempt < max_retries - 1:
                    continue  # Retry outer loop
                else:
                    break  # Fall through to IK

        # Cartesian IK fallback
        pose_msg = Pose()
        pose_msg.position.x = float(x)
        pose_msg.position.y = float(y)
        pose_msg.position.z = float(z)
        from scipy.spatial.transform import Rotation as R
        quat = R.from_euler("xyz", [roll, pitch, yaw]).as_quat()
        pose_msg.orientation.x = float(quat[0])
        pose_msg.orientation.y = float(quat[1])
        pose_msg.orientation.z = float(quat[2])
        pose_msg.orientation.w = float(quat[3])
        self.cartesian_cmd_pub.publish(pose_msg)
        self.get_logger().info(f"[IK] Target: ({x:.3f}, {y:.3f}, {z:.3f})")
        # Wait for IK to complete (up to 15s)
        self._ik_event.clear()
        ik_timeout = 15.0
        ik_start = time.time()
        while time.time() - ik_start < ik_timeout:
            if self._ik_event.wait(timeout=0.5):
                break
        elapsed = time.time() - ik_start
        if self._ik_status in ("IK_COMPLETE", "IK_SOLVED"):
            self.get_logger().info(f"[IK] Complete ({elapsed:.1f}s)")
        else:
            self.get_logger().warn(f"[IK] Wait timeout/status={self._ik_status} ({elapsed:.1f}s)")
        time.sleep(0.5)

    def _open_gripper(self):
        # 保护：抓着物体时禁止张开（place 已先解除 holding 再调用）
        if self.holding_object:
            self.get_logger().warn(
                "Open gripper BLOCKED (holding object, must place first)")
            self._publish_status("Open blocked: holding object")
            return
        cmd = JointState()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.name = ["joint7"]
        cmd.position = [0.06]  # SRDF: open = 0.06 (fingers apart)
        self.joint_ctrl_pub.publish(cmd)
        self.get_logger().info("Gripper opened (joint7=0.06)")

    def _close_gripper(self):
        """缓慢分步闭合：避免高速撞击把物体弹飞。行程 0.06 -> 0.002"""
        for g in [0.05, 0.04, 0.033, 0.03, 0.028, 0.026, 0.024]:
            cmd = JointState()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.name = ["joint7"]
            cmd.position = [g]
            self.joint_ctrl_pub.publish(cmd)
            time.sleep(0.35)
        self.get_logger().info("Gripper closed (slow, joint7=0.002)")

    # 物体几何表（半尺寸，米）: radius / half_height (圆柱近似)
    # 值与 scene_builder.py 定义一致
    # 碰撞盒尺寸 = scene_builder 真实物体尺寸（radius, half_height）。
    # 之前偏大（0.030 起步）导致抓手下放位与盒顶间隙仅 ~15mm，
    # OMPL 目标树采样失败偶发 99999；缩小后间隙恢复到 ~30mm+，
    # 同时接近段已改直线 IK（精确垂直），避障安全性不受影响。
    OBJECT_GEOM = {
        "bottle":    (0.024, 0.060),  # 瓶身 r0.024 h0.12 (+颈 r0.010 h0.03)
        "cup":       (0.024, 0.040),  # 杯子 r0.024 h0.08
        "can":       (0.022, 0.050),  # 罐子 r0.022 h0.10
        "apple":     (0.024, 0.024),  # 球 r0.024
        "red_ball":  (0.024, 0.024),  # 球 r0.024
        "book":      (0.030, 0.015),  # 盒 0.12x0.16x0.03 -> 半尺寸
    }

    def _object_geom(self, name):
        for k, v in self.OBJECT_GEOM.items():
            if k in name.lower():
                return v
        return (0.030, 0.050)

    def _publish_object_collision(self, name, x, y, z):
        """发布物体 collision_object 到 MoveIt2 场景，让规划路径避障"""
        r, hh = self._object_geom(name)
        co = CollisionObject()
        co.header.frame_id = "base_link"  # MoveIt2 规划坐标系
        co.id = f"obj_{name}"
        co.operation = CollisionObject.ADD
        prim = SolidPrimitive()
        if "book" in name.lower():
            # 扁平书用盒状（真实 0.12x0.16x0.03），圆柱近似会显著偏大
            prim.type = SolidPrimitive.BOX
            prim.dimensions = [0.12, 0.16, 0.03]
        else:
            prim.type = SolidPrimitive.CYLINDER
            prim.dimensions = [2.0 * hh, r]  # height, radius
        co.primitives.append(prim)
        p = Pose()
        p.position.x = float(x)
        p.position.y = float(y)
        p.position.z = float(z) - self.ARM_BASE_Z  # mujoco world -> base_link
        p.orientation.w = 1.0
        co.primitive_poses.append(p)
        self.collision_pub.publish(co)
        self.get_logger().info(
            f"[Collision] ADD obj_{name} at mujoco({x:.3f},{y:.3f},{z:.3f}) "
            f"base_link_z={p.position.z:.3f}")

    def _publish_attached(self, name, x, y, z):
        """抓取成功后：先移除 world 物体，再发布 attached object 挂到 link6。

        物体中心相对 link6 的偏移 = (0, 0, -GRIPPER_FINGER_OFFSET)（朝下抓取）。
        MoveIt2 会把 attached 物体视为机械臂一部分，后续抬起/移动路径可正常规划
        （同时解决抓取后回退 MoveIt2 99999 的问题）。
        """
        r, hh = self._object_geom(name)
        # 1) 从 world 移除原位置物体
        co = CollisionObject()
        co.header.frame_id = "world"
        co.id = f"obj_{name}"
        co.operation = CollisionObject.REMOVE
        self.collision_pub.publish(co)
        # 2) 发布 attached object（相对 link6）
        aco = AttachedCollisionObject()
        aco.object.header.frame_id = "link6"
        aco.object.id = f"obj_{name}"
        aco.object.operation = CollisionObject.ADD
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.CYLINDER
        prim.dimensions = [2.0 * hh, r]
        aco.object.primitives.append(prim)
        rel = Pose()
        rel.position.z = -self.GRIPPER_FINGER_OFFSET
        rel.orientation.w = 1.0
        aco.object.pose = rel
        aco.link_name = "link6"
        aco.touch_links = ["link6", "link7", "link8", "gripper_base"]
        self.attached_collision_pub.publish(aco)
        self.get_logger().info(f"[Collision] ATTACH obj_{name} to link6 (world removed)")

    def _remove_collision(self, name):
        co = CollisionObject()
        co.header.frame_id = "world"
        co.id = f"obj_{name}"
        co.operation = CollisionObject.REMOVE
        self.collision_pub.publish(co)
        self.get_logger().info(f"[Collision] REMOVE obj_{name}")

    def _find_object(self, name):
        if self.latest_objects is None:
            return None
        for obj in self.latest_objects.objects:
            if name.lower() in obj.category.lower():
                return obj
        return None

    def _enable_arm(self, enable):
        msg = Bool()
        msg.data = enable
        self.enable_pub.publish(msg)

    def execute_skill_service(self, req, resp):
        result = self._execute_step(req.step)
        resp.result = result
        return resp


def main(args=None):
    rclpy.init(args=args)
    node = SkillExecutorNode()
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

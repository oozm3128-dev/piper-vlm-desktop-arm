#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vla_node.py - OpenVLA 视觉语言动作节点

VLM+VLA 分层架构中的动作层：
- 订阅 camera/image_raw（最新图像）与 user_command（自然语言指令）
- 用 OpenVLA 推理 7-DoF 增量动作（平移3 + 旋转3 + 夹爪1）
- 结合 end_pose（当前末端位姿）计算目标位姿，发布 pos_cmd 给 MoveIt2 执行

输入:
  camera/image_raw (sensor_msgs/Image)  顶视相机图像
  user_command   (std_msgs/String)      自然语言指令（如 "抓取白色杯子"）
  end_pose       (geometry_msgs/Pose)   当前末端位姿（增量模式）
  vla_trigger    (std_msgs/Bool)        触发推理（true=推理一步）
输出:
  vla_action     (std_msgs/Float32MultiArray) 7-DoF 增量动作
  vla_status     (std_msgs/String)       状态反馈
  pos_cmd        (piper_msgs/PosCmd)     目标位姿（对接 MoveIt2，enable_vla_control 时发布）
"""
import os
import math
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String, Bool, Float32MultiArray
from geometry_msgs.msg import Pose

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# 中英文物体映射（与 vlm_planner 一致）
OBJECT_MAP = {
    "杯子": "cup", "白色杯子": "cup", "杯": "cup",
    "瓶子": "bottle", "蓝色瓶子": "bottle", "瓶": "bottle",
    "苹果": "apple", "红苹果": "apple", "红色苹果": "apple",
    "罐子": "can", "红色罐子": "can", "易拉罐": "can", "罐": "can",
    "书": "book", "蓝色书": "book",
    "球": "red_ball", "红球": "red_ball", "红色球": "red_ball",
}
EN_OBJECTS = ["cup", "bottle", "apple", "can", "book", "red_ball"]


def extract_object_en(cmd):
    """从中文指令提取英文物体名"""
    for zh, en in OBJECT_MAP.items():
        if zh in cmd:
            return en
    # 英文直查
    cmd_l = cmd.lower()
    for en in EN_OBJECTS:
        if en in cmd_l:
            return en
    return None


class VLANode(Node):
    def __init__(self):
        super().__init__("vla_node")

        self.declare_parameter(
            "model_path", "",  # 由 launch 参数 vla_model_path 传入；留空则 VLA standby
        )
        self.declare_parameter("unnorm_key", "bridge_orig")
        self.declare_parameter("enable_vla_control", True)
        self.declare_parameter("action_scale", 0.05)  # 平移增量上限 m
        self.declare_parameter("rot_scale", 0.25)     # 旋转增量上限 rad
        self.declare_parameter("max_steps", 5)        # 单指令最大推理步数
        self.declare_parameter("respond_to_user_command", False)  # False=仅 vla_trigger 触发，避免与 skill_executor 双路径冲突

        self.model_path = self.get_parameter("model_path").value
        self.unnorm_key = self.get_parameter("unnorm_key").value
        self.enable_control = self.get_parameter("enable_vla_control").value
        self.respond_to_user = self.get_parameter("respond_to_user_command").value

        # 状态
        self.latest_image = None        # np.ndarray (H,W,3) RGB
        self.latest_pose = None         # geometry_msgs.Pose
        self.current_cmd = None
        self._infer_lock = threading.Lock()

        # 订阅
        self.create_subscription(Image, "camera/image_raw", self.image_cb, 10)
        self.create_subscription(Pose, "end_pose", self.pose_cb, 10)
        self.create_subscription(String, "user_command", self.cmd_cb, 10)
        self.create_subscription(Bool, "vla_trigger", self.trigger_cb, 10)

        # 发布
        self.action_pub = self.create_publisher(Float32MultiArray, "vla_action", 10)
        self.status_pub = self.create_publisher(String, "vla_status", 10)

        # pos_cmd（MoveIt2 执行）
        self.pos_pub = None
        if self.enable_control:
            try:
                from piper_msgs.msg import PosCmd
                self.pos_pub = self.create_publisher(PosCmd, "pos_cmd", 10)
            except Exception as e:
                self.get_logger().warn(f"pos_cmd publisher disabled: {e}")

        # 加载模型（后台线程，不阻塞节点初始化）
        self.vla = None
        self.processor = None
        threading.Thread(target=self._load_model, daemon=True).start()

        self.get_logger().info("VLA Node started (OpenVLA 7B 4bit)")

    # === 模型加载 ===
    def _load_model(self):
        # trust_remote_code=True 仅用于加载可信的 OpenVLA 官方模型权重，
        # 不要用于来源不明的模型，避免执行任意代码。
        if not self.model_path:
            self.get_logger().warn("VLA model_path 为空，跳过模型加载（standby 模式）")
            self._publish_status("VLA standby (no model_path)")
            return
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
        try:
            self.get_logger().info(f"Loading OpenVLA from {self.model_path} ...")
            # trust_remote_code=True：仅限加载可信官方模型，勿用于不明来源权重
            self.processor = AutoProcessor.from_pretrained(
                self.model_path, trust_remote_code=True)
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.vla = AutoModelForVision2Seq.from_pretrained(
                self.model_path,
                trust_remote_code=True,  # 仅限可信官方模型
                quantization_config=bnb,
                device_map={"": 0},
                attn_implementation="eager",
                torch_dtype=torch.bfloat16,
            )
            self.get_logger().info(
                f"OpenVLA loaded! free mem {torch.cuda.mem_get_info()[0]/1e9:.1f}GB")
            self._publish_status("VLA model ready")
        except Exception as e:
            self.get_logger().error(f"VLA model load FAILED: {type(e).__name__}: {e}")
            self._publish_status("VLA load FAILED")

    # === 回调 ===
    def image_cb(self, msg):
        try:
            self.latest_image = np.frombuffer(
                msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        except Exception:
            pass

    def pose_cb(self, msg):
        self.latest_pose = msg

    def cmd_cb(self, msg):
        self.current_cmd = msg.data
        self.get_logger().info(f"VLA received command: {msg.data}")
        if not self.respond_to_user:
            self.get_logger().info("VLA standby mode (respond_to_user_command=False), use /vla_trigger to activate")
            return
        threading.Thread(target=self._run_inference, args=(msg.data,), daemon=True).start()

    def trigger_cb(self, msg):
        if msg.data and self.current_cmd:
            threading.Thread(target=self._run_inference, args=(self.current_cmd,), daemon=True).start()

    def _publish_status(self, s):
        m = String()
        m.data = s
        self.status_pub.publish(m)

    # === 推理 ===
    def _run_inference(self, cmd):
        if not self._infer_lock.acquire(blocking=False):
            self.get_logger().warn("inference busy, skip")
            return
        try:
            if self.vla is None:
                self._publish_status("VLA model not loaded yet")
                return
            if self.latest_image is None:
                self._publish_status("No image available")
                return
            self.get_logger().info("VLA inference started...")
            action = self._predict(cmd)
            self.get_logger().info(f"VLA action: {np.round(action, 4)}")
            self._publish_action(action)
            if self.enable_control:
                self._execute_action(action, cmd)
        except Exception as e:
            import traceback
            self.get_logger().error(f"VLA inference FAILED: {type(e).__name__}: {e}")
            self._publish_status("VLA inference FAILED")
            traceback.print_exc()
        finally:
            self._infer_lock.release()

    def _predict(self, cmd):
        import torch
        from PIL import Image
        obj_en = extract_object_en(cmd)
        if obj_en:
            instruction = f"pick up the {obj_en.replace('_', ' ')}"
        else:
            instruction = cmd
        self.get_logger().info(f"VLA instruction: {instruction}")
        img = self.latest_image.copy()
        pil_img = Image.fromarray(img)
        inputs = self.processor(instruction, pil_img, return_tensors="pt").to("cuda")
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        empty = torch.tensor([[29871]], device="cuda")
        inputs["input_ids"] = torch.cat([inputs["input_ids"], empty], dim=1)
        inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones_like(empty)], dim=1)
        action = self.vla.predict_action(
            **inputs, unnorm_key=self.unnorm_key, do_sample=False)
        return np.asarray(action, dtype=np.float64)

    def _publish_action(self, action):
        m = Float32MultiArray()
        m.data = [float(v) for v in action]
        self.action_pub.publish(m)

    # === 执行对接（增量 → 目标位姿 → pos_cmd）===
    def _execute_action(self, action, cmd):
        if self.pos_pub is None or self.latest_pose is None:
            self._publish_status("No pose / pos_cmd disabled")
            return
        p = self.latest_pose
        # 当前 RPY（假设位姿为 ZYX 欧拉，与系统 roll/pitch/yaw 一致）
        roll, pitch, yaw = self._quat_to_rpy(p.orientation)
        dx, dy, dz = action[0] * 0.05, action[1] * 0.05, action[2] * 0.05
        droll, dpitch, dyaw = (action[3] * 0.25, action[4] * 0.25, action[5] * 0.25)
        gripper = action[6]

        # 增量动作发生在相机系（顶视），近似映射到世界系（相机垂直朝下，方向一致）
        tx = p.position.x + dx
        ty = p.position.y + dy
        tz = p.position.z + dz
        tro = roll + droll
        tpi = pitch + dpitch
        tya = yaw + dyaw

        try:
            from piper_msgs.msg import PosCmd
            cmd_msg = PosCmd()
            cmd_msg.x = float(tx)
            cmd_msg.y = float(ty)
            cmd_msg.z = float(tz)
            cmd_msg.roll = float(tro)
            cmd_msg.pitch = float(tpi)
            cmd_msg.yaw = float(tya)
            cmd_msg.gripper = 0.035 if gripper > 0.5 else 0.06
            cmd_msg.mode1 = 0
            cmd_msg.mode2 = 0
            self.pos_pub.publish(cmd_msg)
            self.get_logger().info(
                f"VLA target pose: ({tx:.3f},{ty:.3f},{tz:.3f}) rpy=({tro:.2f},{tpi:.2f},{tya:.2f}) "
                f"gripper={cmd_msg.gripper}")
            self._publish_status("VLA action executed")
        except Exception as e:
            self.get_logger().warn(f"pos_cmd publish failed: {e}")

    @staticmethod
    def _quat_to_rpy(q):
        x, y, z, w = q.x, q.y, q.z, q.w
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        sinp = 2 * (w * y - z * x)
        pitch = math.asin(max(-1.0, min(1.0, sinp)))
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return roll, pitch, yaw


def main(args=None):
    rclpy.init(args=args)
    node = VLANode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""VLM Task Planner ROS2 Node

Uses Qwen-VL (Tongyi Qianwen) multimodal model for task planning.
Receives user natural language commands and scene descriptions,
outputs structured task plans in JSON.

When the target object is not found in the scene by YOLO/color detection,
sends the camera image to Qwen-VL for visual identification.

When VLM API is unavailable, generates a fallback plan based on
known object positions and keyword matching.
"""
import json
import base64
import re
import rclpy
from rclpy.node import Node
import requests
import threading
import concurrent.futures
import time as _time
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import numpy as np
import cv2

from std_msgs.msg import String
from sensor_msgs.msg import Image
from piper_vlm_interfaces.msg import DetectedObjects3D, TaskPlan, TaskStep


# Known scene objects (matching SceneBuilder._add_coco_objects)
DEFAULT_OBJECTS = {
    "bottle": ("bottle", 0.05, -0.15, 0.812),
    "cup": ("cup", 0.05, 0.15, 0.792),
    "apple": ("apple", 0.28, -0.15, 0.787),
    "can": ("can", 0.28, 0.15, 0.802),
    "book": ("book", -0.10, 0.35, 0.767),
    "red_ball": ("red_ball", 0.15, 0.35, 0.787),
}

GRIPPER_FINGER_OFFSET = 0.1358  # Distance from link6 to gripper fingers

CN_TO_EN = {
    "蓝色瓶子": "bottle", "瓶子": "bottle",
    "白色杯子": "cup", "杯子": "cup",
    "红色苹果": "apple", "苹果": "apple",
    "红色罐子": "can", "罐子": "can",
    "蓝色书": "book", "书": "book",
    "红球": "red_ball", "红色球体": "red_ball"
}


class VLMPlannerNode(Node):
    """VLM Task Planning Node"""

    SYSTEM_PROMPT = """You are a robot task planner. Based on the user's natural language command and the detected objects in the scene, generate a structured task plan.

You MUST output strictly in the following JSON format, with no extra text:

{
  "plan_summary": "Brief plan description",
  "steps": [
    {
      "skill": "pick",
      "target_object": "bottle",
      "target_x": 0.550,
      "target_y": -0.150,
      "target_z": 0.812,
      "target_roll": 0.0,
      "target_pitch": 3.1416,
      "target_yaw": 0.0,
      "description": "Move to bottle and grasp"
    }
  ]
}

Rules (MUST follow strictly):
1. skill can only be: pick, place, move, open_gripper, close_gripper
2. pick = grasp object, place = place object, move = move to position
3. Before pick, MUST add open_gripper step. After pick, MUST add close_gripper step.
4. target_x/y/z MUST be numbers, copy exact coordinates from scene info
5. Default grasp pose: roll=0.0, pitch=3.1416, yaw=0.0
6. Output ONLY JSON, no markdown code blocks, no ```json``` wrapping
7. ALWAYS generate at least one step, even if objects are not detected
8. If user mentions an object, use the scene coordinates for that object
9. Object name mappings: 蓝色瓶子=bottle, 白色杯子=cup, 红色苹果=apple, 红色罐子=can, 蓝色书=book"""

    VLM_DETECTION_PROMPT = """Look at this image from a robot's overhead camera viewing a tabletop.
Find the object described as: "{target_description}"
Return ONLY a JSON object with the object's name and its bounding box.
Format: {{"name": "object_name", "bbox_2d": [x1, y1, x2, y2]}}
Coordinates are in 0-1000 range relative to image size.
If you cannot find the object, return: {{"name": "none", "bbox_2d": [0, 0, 0, 0]}}"""

    def __init__(self):
        super().__init__("vlm_planner")

        # Parameters
        self.declare_parameter("api_key", "")
        self.declare_parameter("api_url", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
        self.declare_parameter("model", "qwen-vl-max")

        self.api_key = self.get_parameter("api_key").value
        self.api_url = self.get_parameter("api_url").value
        self.model = self.get_parameter("model").value

        # State
        self.latest_objects = None
        # 每类别置信度优先缓存：{(category): (DetectedObject3D, timestamp)}
        # 防止低置信度帧（YOLO 兜底 conf~0.6）覆盖高置信度帧
        # （单应主路径 conf=0.99）。stale 超时后允许降级。
        self._obj_cache = {}
        self._obj_cache_stale = 5.0  # 秒；超过则允许低置信度更新
        self.object_map = None  # 多视点扫描融合结果（优先使用）
        self.latest_scene_description = "No object information available."
        self.latest_image = None

        # Subscribers
        self.create_subscription(String, "user_command", self.command_callback, 10)
        self.create_subscription(DetectedObjects3D, "detected_objects_3d", self.objects_callback, 10)
        self.create_subscription(DetectedObjects3D, "object_map", self.object_map_callback, 10)
        self.create_subscription(Image, "camera/image_raw", self.image_callback, 10)

        # Publisher
        self.plan_pub = self.create_publisher(TaskPlan, "task_plan", 10)

        # Status publisher (for GUI feedback)
        self.status_pub = self.create_publisher(String, "vlm_status", 10)

        # 指令去重状态：同指令 10s 窗口内只处理一次。
        # 配合 send_command 确认重试——重复指令仍回 Processing 确认
        # （让发送端停止重发），但跳过任务处理避免重复执行。
        self._last_cmd_text = ""
        self._last_cmd_time = 0.0
        self._cmd_dedup_window = 10.0

        self.get_logger().info("VLM Planner node started!")
        self.get_logger().info(f"Model: {self.model}")
        if not self.api_key:
            self.get_logger().warn("No API key set! Will use fallback plans only.")
            self._publish_status("WARNING: No API key, fallback mode only")

    def _publish_status(self, msg):
        """Publish status for GUI display"""
        self.status_pub.publish(String(data=msg))

    def objects_callback(self, msg):
        now = _time.time()
        for det in msg.objects:
            cat = det.category
            if cat in self._obj_cache:
                old_det, old_ts = self._obj_cache[cat]
                # 置信度更高的检测覆盖；同置信度保留旧的（先到为准，更稳定）
                if det.confidence > old_det.confidence:
                    self._obj_cache[cat] = (det, now)
                elif now - old_ts > self._obj_cache_stale:
                    # 旧缓存过期且新检测有效，允许降级更新
                    self._obj_cache[cat] = (det, now)
            else:
                self._obj_cache[cat] = (det, now)
        # 重建 latest_objects（含缓存中的所有类别）
        from piper_vlm_interfaces.msg import DetectedObjects3D as _DO3D
        merged = _DO3D()
        merged.header = msg.header
        for cat, (det, _ts) in self._obj_cache.items():
            merged.objects.append(det)
        self.latest_objects = merged

    def object_map_callback(self, msg):
        self.object_map = msg
        self.get_logger().info(
            f"[Perception] object_map updated: "
            f"{[o.category for o in msg.objects]}"
        )
        self.latest_scene_description = msg.scene_description

    def image_callback(self, msg):
        """Store latest camera image for VLM visual fallback"""
        try:
            self.latest_image = np.frombuffer(
                msg.data, dtype=np.uint8
            ).reshape(msg.height, msg.width, 3).copy()
        except Exception:
            pass

    def command_callback(self, msg):
        """User command callback - runs in separate thread to avoid blocking executor"""
        user_command = msg.data.strip()
        now = _time.time()
        is_dup = (user_command == self._last_cmd_text
                  and now - self._last_cmd_time < self._cmd_dedup_window)
        self._last_cmd_text = user_command
        self._last_cmd_time = now
        thread = threading.Thread(
            target=self._process_command, args=(msg, is_dup), daemon=True)
        thread.start()

    def _process_command(self, msg, is_duplicate=False):
        """Process user command in background thread"""
        user_command = msg.data
        # 确认信号：重复指令也回（供 send_command 停止重发）
        self._publish_status(f"Processing: {user_command}")
        if is_duplicate:
            self.get_logger().info(
                f"Duplicate command ignored (dedup): {user_command}")
            return
        self.get_logger().info(f"Received command: {user_command}")

        # Build scene description
        scene_info = self._build_scene_info()
        self.get_logger().info(f"Scene info: {scene_info[:200]}")

        # VLM visual detection ENABLED (2026-08-04, path A):
        # Qwen-VL 看图识别目标物体名，坐标由感知单应（精确 0cm）提供。
        # 视觉识别失败不影响主流程（回退感知/真值表）。
        vlm_visual_target = None
        if self.api_key and self.latest_image is not None:
            try:
                self.get_logger().info("VLM visual detection: sending camera image...")
                self._publish_status("VLM visual detection...")
                vlm_visual_target = self._vlm_visual_detect(user_command, self.latest_image)
                if vlm_visual_target:
                    # 坐标校准：感知单应（精确 0cm）优先覆盖 VLM bbox 估算坐标
                    vname = vlm_visual_target["name"].lower().replace(" ", "_")
                    if self.latest_objects:
                        for det in self.latest_objects.objects:
                            if det.category.lower().replace(" ", "_") == vname:
                                vlm_visual_target["x"] = det.x
                                vlm_visual_target["y"] = det.y
                                vlm_visual_target["z"] = det.z
                                break
                    self.get_logger().info(
                        f"VLM visual detected: {vlm_visual_target['name']} "
                        f"at ({vlm_visual_target['x']:.3f}, {vlm_visual_target['y']:.3f})")
                else:
                    self.get_logger().warn("VLM visual detection returned no target")
            except Exception as e:
                self.get_logger().warn(f"VLM visual detection failed ({type(e).__name__}: {e})")

        # Try VLM API for task planning, fall back to hardcoded plan on failure
        task_plan = None
        if self.api_key:
            try:
                self.get_logger().info("Calling VLM API for task planning...")
                self._publish_status("VLM planning...")
                plan_json = self._call_vlm(user_command, scene_info)
                task_plan = self._parse_plan(plan_json, user_command)
                self.get_logger().info(f"VLM plan generated: {task_plan.plan_summary}")
                self._publish_status(f"VLM plan ready: {len(task_plan.steps)} steps")
            except Exception as e:
                self.get_logger().warn(
                    f"VLM planning failed ({type(e).__name__}: {e}), using fallback plan"
                )
                task_plan = None

        if task_plan is None:
            self.get_logger().info("Using fallback plan...")
            self._publish_status("Generating fallback plan...")
            task_plan = self._generate_fallback_plan(user_command, vlm_visual_target)

        self.plan_pub.publish(task_plan)
        self.get_logger().info(
            f"Published task plan with {len(task_plan.steps)} steps: "
            + ", ".join([f"{s.skill}({s.target_object})" for s in task_plan.steps])
        )
        self._publish_status(f"Plan ready: {len(task_plan.steps)} steps")


    def _generate_fallback_plan(self, user_command, vlm_visual_target=None):
        """Generate a fallback task plan when VLM API is unavailable.

        Supports both pick-only and pick-and-place operations.
        For pick-and-place, detects the reference object from the command
        and computes the place position next to it.
        vlm_visual_target: Qwen-VL 视觉识别结果 {name,x,y,z}，优先采用。
        """
        # Find target object from command
        target_name = None
        target_pos = None
        target_en = None

        # Step 0: VLM 视觉识别目标（优先）：识别名映射英文 + 用感知单应坐标
        if vlm_visual_target and vlm_visual_target.get("name"):
            vn = vlm_visual_target["name"].lower().strip()
            vn_en = vn.replace(" ", "_")
            if vn_en in DEFAULT_OBJECTS:
                target_en = vn_en
                target_name = vn_en
                target_pos = (vlm_visual_target["x"], vlm_visual_target["y"],
                              vlm_visual_target.get("z", 0.0))
                self.get_logger().info(
                    f"[VLM-Visual] Target: {target_name} at "
                    f"({target_pos[0]:.3f}, {target_pos[1]:.3f})")
            else:
                self.get_logger().warn(f"[VLM-Visual] Unknown name '{vn}', fallback to text parsing")

        # Step 1: 解析指令中的物体名（中文优先，最长匹配）
        for cn in sorted(CN_TO_EN.keys(), key=len, reverse=True):
            if cn in user_command:
                target_en = CN_TO_EN[cn]
                break
        if target_en is None:
            for en in DEFAULT_OBJECTS:
                if en.lower() in user_command.lower():
                    target_en = en
                    break

        # Step 2: 优先使用多视点扫描结果（object_map），其次实时帧
        # 仅当坐标有效：z 在桌面附近 (0.5-1.2)，x/y 在工作空间 (-0.6..0.6)
        # 演示开关：PIPER_USE_TRUTH_COORDS=1 时跳过感知坐标（感知对部分物体
        # 定位抖动大，演示场景直接用真值表保证抓取稳定）
        import os as _os
        if _os.environ.get("PIPER_USE_TRUTH_COORDS", "0") == "1":
            self.get_logger().info(
                "[Planner] PIPER_USE_TRUTH_COORDS=1, using truth table coords")
            src = None
        else:
            src = self.object_map if (self.object_map is not None
                                      and self.object_map.objects) else self.latest_objects
        if target_en is not None and src is not None:
            # 收集所有有效匹配，取置信度最高的（object_map 多视角确认的簇
            # 由 scan_node 合并，views 信息不随消息传递；实时帧用 confidence）
            best_det = None
            best_conf = 0.0
            for det in src.objects:
                if det.category != target_en and det.category != target_en.replace("_", " "):
                    continue
                dx, dy, dz = det.x, det.y, det.z
                # 桌面物体 z 范围：桌面 0.752 + 物体高 <=0.12 -> 0.65-0.92
                # （0.5-1.2 太宽，机械臂运动中的背景误检 z~1.15 会通过）
                if not (0.65 < dz < 0.92 and abs(dx) < 0.6 and abs(dy) < 0.6):
                    self.get_logger().warn(
                        f"[Perception] Detected {det.category} at "
                        f"({dx:.3f},{dy:.3f},{dz:.3f}) INVALID, skipping"
                    )
                    continue
                conf = det.confidence
                # object_map 来源的簇置信度被 scan_node 设为确认视角数(views)，
                # 实时帧 confidence 为 0.3-0.9。用 confidence 排序即可。
                if conf > best_conf:
                    best_conf = conf
                    best_det = det
            if best_det is not None:
                target_name = best_det.category
                x, y, z = best_det.x, best_det.y, best_det.z
                target_pos = (x, y, z)
                self.get_logger().info(
                    f"[Perception] Using detected {target_name} at "
                    f"({x:.3f}, {y:.3f}, {z:.3f}) from vision "
                    f"(conf={best_conf:.2f})"
                )

        # Step 3: 感知未检测到，回退位置表
        if target_pos is None and target_en is not None and target_en in DEFAULT_OBJECTS:
            target_name, x, y, z = DEFAULT_OBJECTS[target_en]
            target_pos = (x, y, z)
            self.get_logger().info(
                f"[Fallback] Using table position for {target_name}: "
                f"({x:.3f}, {y:.3f}, {z:.3f})"
            )

        # Default to bottle if nothing found
        if target_pos is None:
            self.get_logger().warn("No target object found in command, using bottle as default")
            target_name, x, y, z = DEFAULT_OBJECTS["bottle"]
            target_pos = (x, y, z)

        x, y, z = target_pos

        # Determine action type
        is_pick = any(kw in user_command for kw in [
                "拿", "拡", "抓", "取", "pick", "grab", "grasp", "take"
        ])
        is_place = any(kw in user_command for kw in [
                "放", "place", "put", "drop"
        ])

        # Detect if both pick and place are requested
        is_pick_and_place = is_pick and is_place

        task_plan = TaskPlan()
        task_plan.header.stamp = self.get_clock().now().to_msg()
        task_plan.user_command = user_command

        if is_pick_and_place:
            # Find the reference object for placement
            place_target = None
            place_pos = None
            target_en = target_name.lower()

            # Check Chinese keywords for a second (different) object
            for cn in sorted(CN_TO_EN.keys(), key=len, reverse=True):
                if cn in user_command:
                    en = CN_TO_EN[cn]
                    if en in DEFAULT_OBJECTS and en != target_en:
                        pname, px, py, pz = DEFAULT_OBJECTS[en]
                        place_target = en
                        # Place 0.09m to the right of reference object
                        place_pos = (float(px + 0.09), float(py), float(pz))
                        break

            # Check English keywords
            if place_pos is None:
                for en in DEFAULT_OBJECTS:
                    if en.lower() in user_command.lower() and en != target_en:
                        pname, px, py, pz = DEFAULT_OBJECTS[en]
                        place_target = en
                        place_pos = (float(px + 0.09), float(py), float(pz))
                        break

            # Default: place back at original position
            if place_pos is None:
                place_pos = (float(x), float(y), float(z))

            task_plan.plan_summary = (
                f"Fallback: pick up {target_name} and place next to "
                f"{place_target or 'position'}"
            )

            # Step 1: Open gripper
            step1 = TaskStep()
            step1.skill = "open_gripper"
            step1.target_object = target_name
            step1.description = "Open gripper"
            task_plan.steps.append(step1)

            # Step 2: Move above object
            # 高度 z+0.15（link6 ~0.95）：实测 z+0.15+finger_off=1.088
            # 的垂直朝下位姿不可达（MoveIt2 99999 / IK 发散）
            step2 = TaskStep()
            step2.skill = "move"
            step2.target_object = target_name
            step2.target_x = float(x)
            step2.target_y = float(y)
            step2.target_z = float(z + 0.15)
            step2.target_roll = 0.0
            step2.target_pitch = 3.1416
            step2.target_yaw = 0.0
            step2.description = f"Move above {target_name}"
            task_plan.steps.append(step2)

            # Step 3: Pick (descend and grasp)
            step3 = TaskStep()
            step3.skill = "pick"
            step3.target_object = target_name
            step3.target_x = float(x)
            step3.target_y = float(y)
            step3.target_z = float(z)
            step3.target_roll = 0.0
            step3.target_pitch = 3.1416
            step3.target_yaw = 0.0
            step3.description = f"Grasp {target_name}"
            task_plan.steps.append(step3)

            # Step 4: Move above place position (lifted)
            px, py, pz = place_pos
            step4 = TaskStep()
            step4.skill = "move"
            step4.target_object = target_name
            step4.target_x = float(px)
            step4.target_y = float(py)
            step4.target_z = float(z + 0.15)
            step4.target_roll = 0.0
            step4.target_pitch = 3.1416
            step4.target_yaw = 0.0
            step4.description = "Move above place position"
            task_plan.steps.append(step4)

            # Step 5: Place (descend, open gripper, lift)
            step5 = TaskStep()
            step5.skill = "place"
            step5.target_object = target_name
            step5.target_x = float(px)
            step5.target_y = float(py)
            step5.target_z = float(z)
            step5.target_roll = 0.0
            step5.target_pitch = 3.1416
            step5.target_yaw = 0.0
            step5.description = f"Place {target_name} next to {place_target or 'position'}"
            task_plan.steps.append(step5)

            # Step 6: Lift after place
            # 高度 z+0.25：holding 时 >1.0 会被 skill_executor clamp 到 0.938
            step6 = TaskStep()
            step6.skill = "move"
            step6.target_object = target_name
            step6.target_x = float(px)
            step6.target_y = float(py)
            step6.target_z = float(z + 0.25)
            step6.target_roll = 0.0
            step6.target_pitch = 3.1416
            step6.target_yaw = 0.0
            step6.description = "Lift after place"
            task_plan.steps.append(step6)

        elif is_pick or not is_place:
                task_plan.plan_summary = f"Fallback: pick up {target_name}"

                # Step 1: Open gripper
                step1 = TaskStep()
                step1.skill = "open_gripper"
                step1.target_object = target_name
                step1.description = "Open gripper"
                task_plan.steps.append(step1)

                # Step 2: Move above object
                step2 = TaskStep()
                step2.skill = "move"
                step2.target_object = target_name
                step2.target_x = float(x)
                step2.target_y = float(y)
                step2.target_z = float(z + 0.15)
                step2.target_roll = 0.0
                step2.target_pitch = 3.1416
                step2.target_yaw = 0.0
                step2.description = f"Move above {target_name}"
                task_plan.steps.append(step2)

                # Step 3: Pick (descend and grasp)
                step3 = TaskStep()
                step3.skill = "pick"
                step3.target_object = target_name
                step3.target_x = float(x)
                step3.target_y = float(y)
                step3.target_z = float(z)
                step3.target_roll = 0.0
                step3.target_pitch = 3.1416
                step3.target_yaw = 0.0
                step3.description = f"Grasp {target_name}"
                task_plan.steps.append(step3)

                # Step 4: Lift up
                step4 = TaskStep()
                step4.skill = "move"
                step4.target_object = target_name
                step4.target_x = float(x)
                step4.target_y = float(y)
                step4.target_z = float(z + 0.25)
                step4.target_roll = 0.0
                step4.target_pitch = 3.1416
                step4.target_yaw = 0.0
                step4.description = "Lift object up"
                task_plan.steps.append(step4)
        else:
            task_plan.plan_summary = f"Fallback: place {target_name}"
            step1 = TaskStep()
            step1.skill = "place"
            step1.target_object = target_name
            step1.target_x = float(x)
            step1.target_y = float(y)
            step1.target_z = float(z)
            step1.target_roll = 0.0
            step1.target_pitch = 3.1416
            step1.target_yaw = 0.0
            step1.description = f"Place {target_name}"
            task_plan.steps.append(step1)

        return task_plan
    def _check_target_missing(self, user_command, scene_info):
        """Check if the target object from the command exists in the scene."""
        object_keywords = [
            "bottle", "cup", "can", "box", "book", "ball",
            "瓶子", "杯子", "罐子", "盒子", "书", "球",
            "apple", "banana", "orange", "remote",
            "苹果", "香蕉", "橙子", "遥控器",
            "frisbee", "sports ball",
        ]

        targets_in_command = []
        for kw in object_keywords:
            if kw.lower() in user_command.lower():
                targets_in_command.append(kw.lower())

        if not targets_in_command:
            return False

        scene_lower = scene_info.lower()
        for target in targets_in_command:
            found = target in scene_lower
            if not found:
                en_name = CN_TO_EN.get(target, target)
                if en_name in scene_lower:
                    found = True

            if not found:
                self.get_logger().info(f"Target '{target}' not found in scene")
                return True

        return False

    def _vlm_visual_detect(self, user_command, rgb_image):
        """Use Qwen-VL to visually detect the target object in the image."""
        h, w = rgb_image.shape[:2]

        img_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buffer).decode("utf-8")

        prompt = self.VLM_DETECTION_PROMPT.format(target_description=user_command)

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": 500,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        resp = requests.post(self.api_url, json=payload, headers=headers, timeout=(5, 20))
        resp.raise_for_status()
        result = resp.json()
        text = result["choices"][0]["message"]["content"]
        self.get_logger().info(f"VLM visual detection raw response: {text[:200]}")

        vlm_result = self._parse_vlm_detection(text, w, h)
        if vlm_result is None:
            return None

        bbox_center_x = (vlm_result["bbox"][0] + vlm_result["bbox"][2]) / 2
        bbox_center_y = (vlm_result["bbox"][1] + vlm_result["bbox"][3]) / 2

        coords_3d = self._estimate_3d_from_bbox(bbox_center_x, bbox_center_y, w, h)

        return {
            "name": vlm_result["name"],
            "x": coords_3d[0],
            "y": coords_3d[1],
            "z": coords_3d[2],
        }

    def _parse_vlm_detection(self, text, img_w, img_h):
        """Parse VLM visual detection response to extract object name and bbox."""
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r'^```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```$', '', text)
            text = text.strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r'\{.*?\}', text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    return None
            else:
                return None

        name = data.get("name", "none")
        if name == "none":
            return None

        bbox = data.get("bbox_2d", [0, 0, 0, 0])
        if len(bbox) != 4 or all(v == 0 for v in bbox):
            return None

        x1 = int(bbox[0] / 1000.0 * img_w)
        y1 = int(bbox[1] / 1000.0 * img_h)
        x2 = int(bbox[2] / 1000.0 * img_w)
        y2 = int(bbox[3] / 1000.0 * img_h)

        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(0, min(x2, img_w - 1))
        y2 = max(0, min(y2, img_h - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        return {"name": name, "bbox": [x1, y1, x2, y2]}

    def _estimate_3d_from_bbox(self, cx_px, cy_px, img_w, img_h):
        """Estimate 3D coordinates from 2D bbox center."""
        if self.latest_objects and self.latest_objects.objects:
            xs = [obj.x for obj in self.latest_objects.objects]
            ys = [obj.y for obj in self.latest_objects.objects]
            zs = [obj.z for obj in self.latest_objects.objects]
            avg_z = sum(zs) / len(zs)

            fx = fy = img_h / (2 * np.tan(np.radians(45) / 2))
            cx_img = img_w / 2
            cy_img = img_h / 2

            x_3d = (cx_px - cx_img) * avg_z / fx
            y_3d = (cy_px - cy_img) * avg_z / fy
            z_3d = avg_z * 0.95

            return (x_3d, y_3d, z_3d)

        return (0.0, 0.0, 0.35)

    def _build_scene_info(self):
        """Build scene information text

        ALWAYS includes default scene objects from the known scene layout.
        Also appends any detected objects from perception.
        """
        lines = ["Objects in the scene:"]
        for i, (name, x, y, z) in enumerate(DEFAULT_OBJECTS.values()):
            lines.append(
                f"  {i+1}. {name}, "
                f"3D position: ({x:.3f}, {y:.3f}, {z:.3f})m"
            )

        if self.latest_objects and self.latest_objects.objects:
            lines.append("\nAdditionally detected by perception:")
            for obj in self.latest_objects.objects:
                if obj.z > 2.0 or obj.z < 0:
                    continue
                lines.append(
                    f"  - {obj.category} (confidence: {obj.confidence:.2f}), "
                    f"3D position: ({obj.x:.3f}, {obj.y:.3f}, {obj.z:.3f})m"
                )

        return "\n".join(lines)

    def _call_vlm(self, user_command, scene_info):
        """Call Qwen-VL API for task planning"""
        prompt = f"User command: {user_command}\n\n{scene_info}"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
            "max_tokens": 2000,
        }

        self.get_logger().info(f"VLM API URL: {self.api_url}")
        self.get_logger().info("Sending HTTP request...")

        try:
            response = requests.post(
                self.api_url, headers=headers, json=payload,
                timeout=(5, 20), verify=False
            )
            self.get_logger().info(f"HTTP response status: {response.status_code}")
            response.raise_for_status()
        except requests.exceptions.ConnectTimeout:
            self.get_logger().error("VLM API connect timeout (5s)")
            raise
        except requests.exceptions.ReadTimeout:
            self.get_logger().error("VLM API read timeout (20s)")
            raise
        except requests.exceptions.ConnectionError as e:
            self.get_logger().error(f"VLM API connection error: {e}")
            raise
        except Exception as e:
            self.get_logger().error(f"VLM API request error: {type(e).__name__}: {e}")
            raise

        result = response.json()
        content = result["choices"][0]["message"]["content"]

        # Extract JSON (may be wrapped in markdown)
        if "```json" in content:
            start = content.find("```json") + 7
            end = content.find("```", start)
            content = content[start:end].strip()
        elif "```" in content:
            start = content.find("```") + 3
            end = content.find("```", start)
            content = content[start:end].strip()

        return content

    def _parse_plan(self, plan_json_str, user_command):
        """Parse JSON into TaskPlan message"""
        plan_data = json.loads(plan_json_str)

        task_plan = TaskPlan()
        task_plan.header.stamp = self.get_clock().now().to_msg()
        task_plan.user_command = user_command
        task_plan.plan_summary = (
            plan_data.get("plan_summary", "")
            or plan_data.get("task", "")
            or plan_data.get("summary", "")
        )

        for step_data in plan_data.get("steps", []):
            step = TaskStep()
            skill = step_data.get("skill") or step_data.get("action", "move")
            skill_lower = str(skill).lower()
            if "pick" in skill_lower or "grasp" in skill_lower or "grab" in skill_lower:
                step.skill = "pick"
            elif "place" in skill_lower or "drop" in skill_lower:
                step.skill = "place"
            elif "open" in skill_lower:
                step.skill = "open_gripper"
            elif "close" in skill_lower:
                step.skill = "close_gripper"
            elif "move" in skill_lower or "go" in skill_lower:
                step.skill = "move"
            else:
                step.skill = "move"

            step.target_object = (
                step_data.get("target_object")
                or step_data.get("object", "")
            )

            if "target_x" in step_data:
                step.target_x = float(step_data["target_x"])
            elif "target_position" in step_data and len(step_data["target_position"]) >= 3:
                step.target_x = float(step_data["target_position"][0])
            elif "position" in step_data and len(step_data["position"]) >= 3:
                step.target_x = float(step_data["position"][0])
            else:
                step.target_x = 0.0

            if "target_y" in step_data:
                step.target_y = float(step_data["target_y"])
            elif "target_position" in step_data and len(step_data["target_position"]) >= 3:
                step.target_y = float(step_data["target_position"][1])
            elif "position" in step_data and len(step_data["position"]) >= 3:
                step.target_y = float(step_data["position"][1])
            else:
                step.target_y = 0.0

            if "target_z" in step_data:
                step.target_z = float(step_data["target_z"])
            elif "target_position" in step_data and len(step_data["target_position"]) >= 3:
                step.target_z = float(step_data["target_position"][2])
            elif "position" in step_data and len(step_data["position"]) >= 3:
                step.target_z = float(step_data["position"][2])
            else:
                step.target_z = 0.0

            step.target_roll = float(step_data.get("target_roll", 0.0))
            step.target_pitch = float(step_data.get("target_pitch", 3.1416))
            step.target_yaw = float(step_data.get("target_yaw", 0.0))
            step.description = (
                step_data.get("description")
                or step_data.get("action", "")
            )

            # Override coordinates with known object positions.
            # VLM may return incorrect coordinates; always use scene ground truth.
            # NOTE: place step is EXCLUDED - its position is a placement semantic
            # (e.g. "next to red_ball"), NOT the grasped object's own position.
            # Overriding it with the grasped object's coordinates would undo the
            # VLM's placement intent (bottle would be put back at its origin).
            if step.skill == "move" and step.target_object:
                # Move step: safe approach height ABOVE the object, not the
                # object's raw z. Using the raw z drives the gripper into the
                # table while an object is still attached.
                obj_name = step.target_object.lower().strip()
                finger_off = GRIPPER_FINGER_OFFSET
                matched = False
                cz = None
                if obj_name in DEFAULT_OBJECTS:
                    _, cx, cy, cz = DEFAULT_OBJECTS[obj_name]
                    matched = True
                else:
                    for cn_key, en_val in CN_TO_EN.items():
                        if cn_key in step.target_object or en_val in obj_name:
                            if en_val in DEFAULT_OBJECTS:
                                _, cx, cy, cz = DEFAULT_OBJECTS[en_val]
                                matched = True
                            break
                if matched and cz is not None:
                    step.target_x = float(cx)
                    step.target_y = float(cy)
                    step.target_z = float(cz + 0.06 + finger_off)
                    self.get_logger().info(
                        f"Override(move safe): {step.target_object} -> "
                        f"({cx:.3f}, {cy:.3f}, {cz + 0.06 + finger_off:.3f})"
                    )
            elif step.skill == "move" and not step.target_object:
                # 无 target_object 的 move：若坐标接近某物体且 z≈物体高度，
                # 抬升到安全高度（避免 move 到物体原始位置导致撞瓶）
                for obj_name, (_, cx, cy, cz) in DEFAULT_OBJECTS.items():
                    dx = abs(step.target_x - cx)
                    dy = abs(step.target_y - cy)
                    dz = abs(step.target_z - cz)
                    if dx < 0.05 and dy < 0.05 and dz < 0.05:
                        step.target_z = float(cz + 0.06 + GRIPPER_FINGER_OFFSET)
                        self.get_logger().info(
                            f"Override(move safe no-obj): {obj_name} -> z={cz + 0.06 + GRIPPER_FINGER_OFFSET:.3f}"
                        )
                        break
            elif step.skill == "pick" and step.target_object:
                obj_name = step.target_object.lower().strip()
                # Check English names
                if obj_name in DEFAULT_OBJECTS:
                    _, cx, cy, cz = DEFAULT_OBJECTS[obj_name]
                    step.target_x = float(cx)
                    step.target_y = float(cy)
                    step.target_z = float(cz)
                    self.get_logger().info(
                        f"Override: {obj_name} -> ({cx:.3f}, {cy:.3f}, {cz:.3f})"
                    )
                else:
                    # Check Chinese names
                    for cn_key, en_val in CN_TO_EN.items():
                        if cn_key in step.target_object or en_val in obj_name:
                            if en_val in DEFAULT_OBJECTS:
                                _, cx, cy, cz = DEFAULT_OBJECTS[en_val]
                                step.target_x = float(cx)
                                step.target_y = float(cy)
                                step.target_z = float(cz)
                                self.get_logger().info(
                                    f"Override(CN): {en_val} -> ({cx:.3f}, {cy:.3f}, {cz:.3f})"
                                )
                            break

            task_plan.steps.append(step)

        return task_plan


def main(args=None):
    rclpy.init(args=args)
    node = VLMPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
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

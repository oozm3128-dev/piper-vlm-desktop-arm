#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-view Scan Node

主动多视点扫描：将机械臂依次移动到多个俯瞰位，
在每个位置采集感知检测（detected_objects_3d），
跨视角聚类融合（同类别、近距离视为同一物体），
发布全局 object_map（DetectedObjects3D）。

用法：
  python3 scan_node.py [--dwell 1.5] [--merge-dist 0.15]
"""
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from piper_msgs.msg import PosCmd
from std_msgs.msg import String
from piper_vlm_interfaces.msg import DetectedObjects3D, DetectedObject3D
import math
import time
import threading
import numpy as np


# 扫描路径：覆盖桌面 6 个物体正上方的网格（新布局全部可达）
DEFAULT_SCAN_POSES = [
    (0.05, -0.15, 1.008, 0.0, math.pi, 0.0),     # bottle
    (0.05, 0.15, 1.008, 0.0, math.pi, 0.0),      # cup
    (0.28, -0.15, 1.008, 0.0, math.pi, 0.0),     # apple
    (0.28, 0.15, 1.008, 0.0, math.pi, 0.0),      # can
    (-0.10, 0.35, 1.008, 0.0, math.pi, 0.0),     # book
    (0.15, 0.35, 1.008, 0.0, math.pi, 0.0),      # red_ball
]

MERGE_DIST = 0.20       # 簇合并距离 (m)：同物体跨视角漂移约 0.15m，bottle-apple 相距 0.2m
MIN_VIEWS = 1           # 簇最少被几个视角确认才发布（单视角准确检测也发布）
DWELL_TIME = 1.5        # 每个视角停留采集时间 (s)
SETTLE_TIME = 2.0       # 到达后等待感知稳定 (s)
MOVE_TIMEOUT = 30.0     # 单次移动超时 (s)
Z_MIN, Z_MAX = 0.5, 1.2  # 有效 z 范围（桌面附近）

# 场景物体先验位置（SceneBuilder 定义，用于修正颜色检测的类别混淆：
# 红 can/apple/red_ball 同色、蓝 book/bottle 同色，仅靠颜色无法区分）
SCENE_OBJECTS = {
    "bottle": (0.05, -0.15),
    "cup": (0.05, 0.15),
    "apple": (0.28, -0.15),
    "can": (0.28, 0.15),
    "book": (-0.10, 0.35),
    "red_ball": (0.15, 0.35),
}
PRIOR_MATCH_DIST = 0.20  # 位置匹配距离：容纳斜视视角坐标偏差（实测 ~0.17m），物体最小间距 0.25m


class ScanNode(Node):
    def __init__(self):
        super().__init__("scan_node")
        self.pos_pub = self.create_publisher(PosCmd, "pos_cmd", 10)
        self.map_pub = self.create_publisher(DetectedObjects3D, "object_map", 10)

        self.moveit_status = ""
        self.moveit_event = None
        self.latest_objects = None
        self.objects_updated = False

        self.create_subscription(String, "moveit_status",
                                 self.moveit_status_cb, 10)
        self.create_subscription(DetectedObjects3D, "detected_objects_3d",
                                 self.objects_cb, 10)

        # 融合结果：每簇 = [category, x, y, z, conf, views]
        self.clusters = []

        # 可调参数（main 可覆盖）
        self.DWELL_TIME = DWELL_TIME
        self.MERGE_DIST = MERGE_DIST
        self.MIN_VIEWS = MIN_VIEWS
        self.SETTLE_TIME = SETTLE_TIME

    def moveit_status_cb(self, msg):
        self.moveit_status = msg.data

    def objects_cb(self, msg):
        self.latest_objects = msg
        self.objects_updated = True

    def _send_pos(self, x, y, z, roll, pitch, yaw):
        cmd = PosCmd()
        cmd.x, cmd.y, cmd.z = x, y, z
        cmd.roll, cmd.pitch, cmd.yaw = roll, pitch, yaw
        cmd.gripper = 0.0
        self.pos_pub.publish(cmd)

    def move_to(self, pose):
        """发布 pos_cmd 并等待 MoveIt2 执行完成。"""
        x, y, z, roll, pitch, yaw = pose
        self.moveit_status = ""
        self._send_pos(x, y, z, roll, pitch, yaw)
        self.get_logger().info(f"[Scan] Move to ({x:.2f},{y:.2f},{z:.2f}) "
                               f"pitch={pitch:.2f}")
        start = time.time()
        while time.time() - start < MOVE_TIMEOUT:
            time.sleep(0.2)
            if self.moveit_status in ("EXECUTION_COMPLETE", "PLAN_FAILED"):
                break
        if self.moveit_status == "EXECUTION_COMPLETE":
            self.get_logger().info("[Scan] Move OK")
            return True
        self.get_logger().warn(f"[Scan] Move status: {self.moveit_status}")
        return False

    def collect_view(self):
        """收集当前视角的稳定检测（连续采样，取最后一次有效帧）。"""
        self.objects_updated = False
        # 等感知出新帧
        start = time.time()
        while time.time() - start < 3.0:
            time.sleep(0.3)
            if self.objects_updated:
                break
        time.sleep(self.DWELL_TIME)
        # 取最新帧
        return self._extract_valid(self.latest_objects)
    @staticmethod
    def _extract_valid(msg):
        if msg is None:
            return []
        out = []
        for o in msg.objects:
            if Z_MIN < o.z < Z_MAX and abs(o.x) < 0.6 and abs(o.y) < 0.6:
                out.append(o)
        return out

    @staticmethod
    def _fix_category_by_prior(x, y, category):
        """用场景位置先验修正类别（颜色检测混淆同色物体）。"""
        best_name, best_d = None, PRIOR_MATCH_DIST
        for name, (px, py) in SCENE_OBJECTS.items():
            d = math.hypot(x - px, y - py)
            if d < best_d:
                best_d = d
                best_name = name
        if best_name is not None and best_name != category:
            return best_name
        return category

    def merge_detections(self, dets):
        """将一帧检测融合进簇：按 3D 距离聚类（忽略类别），簇类别取多数投票。

        坐标保留首个检测（通常是正上方视角最准），不跨视角平均：
        斜视角反投影误差大会污染正上方视角的精确坐标。
        类别用场景位置先验修正（颜色检测混淆同色物体）。
        """
        for d in dets:
            # z 范围过滤（桌面物体高度），异常丢弃
            if not (0.68 < d.z < 0.92):
                continue
            # 类别信任感知输出：感知主程序已用动态锚点(实时 object_poses)
            # + 单应映射给出精确类别，静态先验(SCENE_OBJECTS)会因物体被
            # 撞移而错误覆盖，故不再修正。
            best = None
            best_d = self.MERGE_DIST
            for c in self.clusters:
                dist = math.hypot(c["x"] - d.x, c["y"] - d.y)
                if dist < best_d:
                    best_d = dist
                    best = c
            if best is None:
                self.clusters.append({
                    "category": d.category,
                    "x": d.x, "y": d.y, "z": d.z,
                    "conf": d.confidence, "views": 1,
                })
            else:
                # 类别/坐标保留首个检测（正上方视角最可靠），
                # 后续视角仅用于确认（views）和置信度提升
                best["conf"] = max(best["conf"], d.confidence)
                best["views"] += 1

    def publish_map(self):
        msg = DetectedObjects3D()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        # 只发布被 >= MIN_VIEWS 个视角确认的簇
        confirmed = [c for c in self.clusters if c["views"] >= self.MIN_VIEWS]
        msg.scene_description = (f"Multi-view scan found {len(confirmed)} "
                                 f"confirmed objects (from {len(self.clusters)} raw)")
        for c in confirmed:
            o = DetectedObject3D()
            o.category = c["category"]
            # confidence 编码确认视角数：多视角确认的簇更可靠，
            # planner 按 confidence 选目标时自然偏好它们
            o.confidence = c["conf"] + 0.05 * c["views"]
            o.x, o.y, o.z = c["x"], c["y"], c["z"]
            o.size_x = o.size_y = o.size_z = 0.06
            msg.objects.append(o)
        self.map_pub.publish(msg)
        summary = ", ".join(
            "{}:({:.3f},{:.3f},{:.3f})x{}".format(c["category"], c["x"], c["y"], c["z"], c["views"])
            for c in confirmed
        )
        self.get_logger().info(f"[Scan] object_map published: {summary}")

    def run_scan(self, poses):
        for i, pose in enumerate(poses):
            self.get_logger().info(f"[Scan] === Viewpoint {i+1}/{len(poses)} ===")
            ok = self.move_to(pose)
            time.sleep(SETTLE_TIME if ok else 0.5)
            dets = self.collect_view()
            self.get_logger().info(
                f"[Scan] view {i+1}: {len(dets)} valid detections: "
                f"{[d.category for d in dets]}")
            self.merge_detections(dets)
        self.publish_map()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dwell", type=float, default=DWELL_TIME)
    parser.add_argument("--merge-dist", type=float, default=MERGE_DIST)
    args, unknown = parser.parse_known_args()

    rclpy.init()
    node = ScanNode()
    node.DWELL_TIME = args.dwell
    node.MERGE_DIST = args.merge_dist
    node.SETTLE_TIME = SETTLE_TIME
    # 后台线程 spin，主线程跑扫描逻辑
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        node.run_scan(DEFAULT_SCAN_POSES)
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

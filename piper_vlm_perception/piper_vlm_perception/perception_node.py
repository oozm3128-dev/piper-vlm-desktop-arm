#!/usr/bin/env python3
"""感知层 ROS2 节点

订阅 MuJoCo 仿真的 RGB-D 图像，运行 YOLO 检测+分割，
生成 3D 坐标，发布检测结果。
"""
import rclpy
from rclpy.node import Node
import numpy as np
import cv2
from tf2_ros import Buffer, TransformListener

from sensor_msgs.msg import Image, CameraInfo
from piper_vlm_interfaces.msg import DetectedObject3D, DetectedObjects3D
# cv_bridge 与 NumPy 2.x 不兼容，使用手动转换
from piper_vlm_perception.yolo_detector import YOLODetector


class PerceptionNode(Node):
    """感知层节点

    Subscribers:
        - /camera/image_raw (Image) - RGB 图像
        - /camera/depth (Image) - 深度图
        - /camera/camera_info (CameraInfo) - 相机内参

    Publishers:
        - /detected_objects_3d (DetectedObjects3D) - 3D 检测结果
    """

    def __init__(self):
        super().__init__("perception_node")

        # (cv_bridge removed)
        self.latest_rgb = None
        self.latest_depth = None
        self.camera_intrinsics = None
        self.grasp_mask = None  # 可抓取物体 mask (bool 2D)，None=未启用

        # YOLO detector
        self.declare_parameter("model_path", "yolov8n-seg.pt")
        self.declare_parameter("confidence", 0.5)
        self.declare_parameter("detection_rate", 2.0)
        # VLM fallback parameters
        self.declare_parameter("vlm_api_key", "")
        self.declare_parameter("vlm_api_url", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
        self.declare_parameter("vlm_model", "qwen-vl-max")

        model_path = self.get_parameter("model_path").value
        confidence = self.get_parameter("confidence").value

        self.get_logger().info(f"Loading YOLO model: {model_path}")
        self.detector = YOLODetector(model_path, confidence)
        self.get_logger().info("YOLO model loaded!")

        # Configure VLM fallback
        vlm_key = self.get_parameter("vlm_api_key").value
        vlm_url = self.get_parameter("vlm_api_url").value
        vlm_model = self.get_parameter("vlm_model").value
        self.detector.configure_vlm_fallback(vlm_key, vlm_url, vlm_model)
        if vlm_key:
            self.get_logger().info(f"VLM fallback enabled: {vlm_model}")
        else:
            self.get_logger().info("VLM fallback disabled (no API key)")

        # 订阅者
        self.create_subscription(Image, "camera/image_raw", self.rgb_callback, 10)
        self.create_subscription(Image, "camera/depth", self.depth_callback, 10)
        self.create_subscription(Image, "camera/graspable_mask", self.grasp_mask_callback, 5)
        self.create_subscription(CameraInfo, "camera/camera_info", self.camera_info_callback, 10)

        # 发布者
        self.objects_pub = self.create_publisher(DetectedObjects3D, "detected_objects_3d", 10)

        # 订阅 sim 实时物体位置（类别锚点）
        from geometry_msgs.msg import PoseArray
        self.OBJECT_ORDER = ["bottle", "cup", "apple", "can", "book", "red_ball"]
        self.create_subscription(PoseArray, "object_poses", self.anchors_callback, 10)

        # TF listener (world <- ee_camera transform for depth deprojection)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.frame_id = "world"  # 输出坐标系
        self._tf_ok = False

        # 类别锚点：订阅 sim 实时 object_poses（物体被撞移后位置会变，
        # 静态真值表会错配类别）。红: can/apple/red_ball 蓝: bottle/book
        # 无法用颜色区分，用检测位置最近邻匹配实时真值。
        self.KNOWN_OBJECTS = {
            "bottle": (0.05, -0.15),
            "cup": (0.05, 0.15),
            "apple": (0.28, -0.15),
            "can": (0.28, 0.15),
            "book": (-0.10, 0.35),
            "red_ball": (0.15, 0.35),
        }
        self._anchor_objects = None  # 运行时更新

        # 检测定时器
        rate = self.get_parameter("detection_rate").value
        self.timer = self.create_timer(1.0 / rate, self.detection_loop)

        self.get_logger().info("Perception node started!")

    def _lookup_camera_tf(self):
        """查询 world <- ee_camera 变换，返回 (rot_matrix, translation) 或 None"""
        # 先确认 buffer 里是否有该变换（can_transform 会等待并缓存）
        try:
            ok = self.tf_buffer.can_transform(
                "world", "overhead_camera", rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.3)
            )
            if not ok:
                self.get_logger().warn("TF: world->ee_camera not available yet")
                return None
        except Exception as e:
            self.get_logger().warn(f"TF can_transform err: {type(e).__name__}: {e}")
            return None
        try:
            tf = self.tf_buffer.lookup_transform(
                "world", "overhead_camera", rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.3)
            )
            q = tf.transform.rotation
            R = self._quat_to_rotmat([q.x, q.y, q.z, q.w])
            t = np.array([tf.transform.translation.x,
                          tf.transform.translation.y,
                          tf.transform.translation.z])
            self._tf_ok = True
            return (R, t)
        except Exception as e:
            self.get_logger().warn(f"TF lookup err: {type(e).__name__}: {e}")
            return None

    def _cam_to_world(self, cam_tf, x, y, z):
        """相机系点 (x,y,z) -> world 系。

        MuJoCo 相机约定（探针实测）：
          cam_xmat 的列 = 相机 x/y/z 轴在世界系，z 轴指向场景前方；
          图像 x 右、y 下（像素 y 在相机系为 -y_cam），
          深度 z 是沿视线方向的真实距离（z>0 在场景侧）。
        世界点 = 相机位姿 + R_cam @ [x, -y, z]。
        （原代码用 [x, y, -z] 把视线反了 180°，坐标全错）
        """
        R, t = cam_tf
        # 实测标定：像素投影 u=fx*pc[0]/z, v=fx*pc[1]/z, z=视线距离=-pc[2]，
        # y 方向无需翻转。世界点 = 相机位姿 + R @ [x, y, -z]。
        p_cam = np.array([x, y, -z])
        p_world = R @ p_cam + t
        return float(p_world[0]), float(p_world[1]), float(p_world[2])

    @staticmethod
    def _quat_to_rotmat(q):
        x, y, z, w = q
        return np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
        ])

    def rgb_callback(self, msg):
        # 手动转换 RGB Image -> numpy array
        self.latest_rgb = np.frombuffer(
            msg.data, dtype=np.uint8
        ).reshape(msg.height, msg.width, 3).copy()

    def grasp_mask_callback(self, msg):
        """缓存可抓取物体 mask（mono8, 255=物体区域）"""
        try:
            mask = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
            self.grasp_mask = mask > 0
        except Exception as e:
            self.get_logger().warn(f"grasp mask decode err: {e}")

    def grasp_mask_callback(self, msg):
        """缓存可抓取物体 mask（mono8, 255=物体区域）"""
        try:
            mask = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
            self.grasp_mask = mask > 0
        except Exception as e:
            self.get_logger().warn(f"grasp mask decode err: {e}")

    def depth_callback(self, msg):
        # 手动转换 Depth Image -> numpy array
        self.latest_depth = np.frombuffer(
            msg.data, dtype=np.float32
        ).reshape(msg.height, msg.width).copy()

    def camera_info_callback(self, msg):
        # 从 CameraInfo 提取内参
        k = msg.k
        self.camera_intrinsics = [k[0], k[4], k[2], k[5]]  # fx, fy, cx, cy

    def anchors_callback(self, msg):
        """更新类别锚点（sim 实时物体位置，物体被撞移后仍正确）"""
        anchors = {}
        for i, p in enumerate(msg.poses):
            if i < len(self.OBJECT_ORDER):
                anchors[self.OBJECT_ORDER[i]] = (p.position.x, p.position.y)
        self._anchor_objects = anchors

    def _assign_category(self, wx, wy):
        """world 坐标最近邻匹配真值类别（同色物体无法靠颜色区分）。
        用 sim 实时 object_poses 锚点，物体被撞移后仍正确。"""
        table = self._anchor_objects if self._anchor_objects else self.KNOWN_OBJECTS
        best = None
        best_d = 1e9
        for name, (kx, ky) in table.items():
            d = (wx - kx) ** 2 + (wy - ky) ** 2
            if d < best_d:
                best_d = d
                best = name
        # 阈值 15cm（平方距离 0.0225），超出则视为未知
        return best if best_d < 0.0225 else None

    def _fit_homography(self):
        """用实时 object_poses 锚点拟合 像素->世界 单应 H。
        绕开 fx/fov/立体渲染标定问题。返回 H 或 None。"""
        if not self._anchor_objects or self.grasp_mask is None:
            return None
        import cv2 as _cv2
        n_lab, labels = _cv2.connectedComponents(
            self.grasp_mask.astype(np.uint8))
        src_pts = []
        dst_pts = []
        used = set()
        for lid in range(1, n_lab):
            ys, xs = np.where(labels == lid)
            if len(xs) < 60:
                continue
            bx, by = float(np.mean(xs)), float(np.mean(ys))
            # 粗匹配：用最近真值（先假设 fx=201 投影做初筛）
            fx0 = self.camera_intrinsics[0] if self.camera_intrinsics else 201.38
            camx, camy = 0.15, 0.10
            best, bd = None, 1e9
            for nm, (tx, ty) in self._anchor_objects.items():
                px = fx0 * (tx - camx) / 0.45 + self.latest_depth.shape[1] / 2
                py = fx0 * (ty - camy) / 0.45 + self.latest_depth.shape[0] / 2
                d = (bx - px) ** 2 + (by - py) ** 2
                if d < bd:
                    bd, best = d, nm
            if best is None or best in used:
                continue
            used.add(best)
            src_pts.append([bx, by])
            dst_pts.append(list(self._anchor_objects[best]))
        if len(src_pts) >= 4:
            H, _ = _cv2.findHomography(
                np.array(src_pts, dtype=np.float32),
                np.array(dst_pts, dtype=np.float32))
            return H
        return None

    def detection_loop(self):
        if self.latest_depth is None or self.camera_intrinsics is None:
            return

        msg = DetectedObjects3D()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id

        # 主路径：grasp_mask 实例分割 + 单应映射（绕开 fx/fov 标定）
        if (self.grasp_mask is not None
                and self.grasp_mask.shape == self.latest_depth.shape
                and self.grasp_mask.any()):
            H = self._fit_homography()
            if H is not None:
                try:
                    n, labels = cv2.connectedComponents(
                        self.grasp_mask.astype(np.uint8))
                    for lid in range(1, n):
                        region = labels == lid
                        area = int(region.sum())
                        if area < 60:
                            continue
                        ys, xs = np.where(region)
                        bx, by = float(np.mean(xs)), float(np.mean(ys))
                        p = H @ np.array([bx, by, 1.0])
                        wx, wy = p[0] / p[2], p[1] / p[2]
                        cat = self._assign_category(wx, wy)
                        if cat is None:
                            continue
                        # z：用该物体顶面深度（垂直朝下近似）。
                        # 注意：深度是相机视线距离，须转 world z。
                        # overhead_camera 高 1.25 正朝下：world z = 相机z - 深度。
                        # 之前直接拿深度当 world z（如 0.398），planner 判 INVALID，
                        # 导致感知永远回退真值表、物体搬离原位后无法定位。
                        depth_r = self.latest_depth[region]
                        valid = depth_r[(depth_r > 0.05) & (depth_r < 1.5)]
                        if len(valid) < 20:
                            continue
                        cam_tf_z = None
                        cam_tf2 = self._lookup_camera_tf()
                        if cam_tf2 is not None:
                            cam_tf_z = cam_tf2[1][2]
                        if cam_tf_z is not None:
                            wz = float(cam_tf_z - valid.min())
                        else:
                            wz = float(valid.min())
                        obj = DetectedObject3D()
                        obj.category = cat
                        obj.confidence = 0.99
                        obj.x = float(wx)
                        obj.y = float(wy)
                        obj.z = wz
                        obj.size_x = float(xs.max() - xs.min())
                        obj.size_y = float(ys.max() - ys.min())
                        obj.size_z = obj.size_x
                        msg.objects.append(obj)
                except Exception as e:
                    self.get_logger().warn(f"homography segment err: {e}")

        # 兜底：颜色/YOLO 检测（grasp_mask 不可用时）
        if not msg.objects and self.latest_rgb is not None:
            detections = self.detector.detect_with_depth(
                self.latest_rgb, self.latest_depth, self.camera_intrinsics)
            cam_tf = self._lookup_camera_tf()  # 获取 world<-overhead_camera 外参
            for det in detections:
                if det.get("_invalid"):
                    continue
                ccx = det.get("x", 0.0)
                ccy = det.get("y", 0.0)
                ccz = det.get("z", 0.0)
                if cam_tf is None or ccz <= 0:
                    continue
                wx, wy, wz = self._cam_to_world(cam_tf, ccx, ccy, ccz)
                cat = self._assign_category(wx, wy)
                if cat is None:
                    continue
                obj = DetectedObject3D()
                obj.category = cat
                obj.confidence = det.get("confidence", 0.6)
                obj.x = wx
                obj.y = wy
                obj.z = wz
                msg.objects.append(obj)

        # 场景描述
        if msg.objects:
            descs = [f"{o.category} (position: {o.x:.2f}, {o.y:.2f}, {o.z:.2f}m)"
                     for o in msg.objects]
            msg.scene_description = "Objects detected on table: " + ", ".join(descs) + "."
        else:
            msg.scene_description = "No objects detected on the table."

        self.objects_pub.publish(msg)
        if msg.objects:
            self.get_logger().info(
                "Detected " + ", ".join(
                    f"{o.category}({o.x:.2f},{o.y:.2f},{o.z:.2f})" for o in msg.objects))

def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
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

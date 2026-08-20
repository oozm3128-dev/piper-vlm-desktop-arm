#!/usr/bin/env python3
"""YOLO detection + segmentation module

Uses YOLOv8-seg for object detection and instance segmentation.
Always runs color-based detection in parallel (since MuJoCo geometries
are misclassified by YOLO), then merges results with color labels
taking priority. VLM fallback is used as last resort.
"""
import os
import tempfile
import numpy as np
import cv2
from ultralytics import YOLO
from piper_vlm_perception.vlm_fallback_detector import VLMFallbackDetector


class YOLODetector:
    """YOLO object detection + segmentation, with color + VLM fallback"""

    GRASPABLE_CLASSES = {
        "bottle": "bottle",
        "cup": "cup",
        "can": "can",
        "box": "box",
        "book": "book",
        "remote": "remote",
        "cell phone": "cell phone",
        "scissors": "scissors",
        "teddy bear": "teddy bear",
        "apple": "apple",
        "orange": "orange",
        "banana": "banana",
        "bowl": "bowl",
        "vase": "vase",
    }

    # HSV color ranges (H: 0-180, S: 0-255, V: 0-255)
    # Widened to account for MuJoCo rendering + lighting effects
    COLOR_RANGES = {
        "blue": {
            "lower": np.array([90, 60, 50]),
            "upper": np.array([135, 255, 255]),
            "label": "bottle",
        },
        "white": {
            "lower": np.array([0, 0, 160]),
            "upper": np.array([180, 60, 255]),
            "label": "cup",
        },
        "red": {
            "lower1": np.array([0, 60, 60]),
            "upper1": np.array([15, 255, 255]),
            "lower2": np.array([160, 60, 60]),
            "upper2": np.array([180, 255, 255]),
            "label": "apple",
        },
        "yellow": {
            "lower": np.array([15, 60, 60]),
            "upper": np.array([40, 255, 255]),
            "label": "banana",
        },
        "green": {
            "lower": np.array([30, 60, 50]),
            "upper": np.array([90, 255, 255]),
            "label": "can",
        },
    }

    def __init__(self, model_path="yolov8n-seg.pt", confidence=0.5):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self._yolo_failed_count = 0
        self._vlm_detector = None
        self._vlm_api_key = None
        self._vlm_api_url = None
        self._vlm_model = None
        self._debug_frame_count = 0

    def configure_vlm_fallback(self, api_key, api_url, model="qwen-vl-max"):
        """Configure VLM fallback for when YOLO fails"""
        self._vlm_api_key = api_key
        self._vlm_api_url = api_url
        self._vlm_model = model
        if api_key:
            self._vlm_detector = VLMFallbackDetector(api_key, api_url, model)
            print("[YOLODetector] VLM fallback configured")
        else:
            print("[YOLODetector] VLM fallback disabled (no API key)")

    def detect(self, rgb_image):
        """Detect objects in image using YOLO"""
        results = self.model(rgb_image, conf=self.confidence)
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for i, box in enumerate(result.boxes):
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                # 只保留可抓取类别（过滤 airplane/stop sign 等误检）
                if cls_name not in self.GRASPABLE_CLASSES:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                mask = None
                mask_x = []
                mask_y = []
                if result.masks is not None and i < len(result.masks):
                    mask_data = result.masks.data[i].cpu().numpy()
                    mask = cv2.resize(mask_data, (rgb_image.shape[1], rgb_image.shape[0]))
                    mask = mask > 0.5
                    ys, xs = np.where(mask)
                    if len(xs) > 0:
                        step = max(1, len(xs) // 100)
                        mask_x = xs[::step].tolist()
                        mask_y = ys[::step].tolist()
                detections.append({
                    "category": cls_name,
                    "confidence": conf,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "mask": mask,
                    "mask_x": mask_x,
                    "mask_y": mask_y,
                })
        return detections

    def detect_with_depth(self, rgb_image, depth_image, camera_intrinsics=None):
        """Detect objects and compute 3D coordinates"""
        # 1. YOLO detection (always run)
        yolo_detections = self.detect(rgb_image)

        # 2. Color detection (always run in parallel)
        color_detections = self._color_based_detection(rgb_image)

        # 3. Merge: color labels override YOLO for overlapping bboxes
        detections = self._merge_detections(
            yolo_detections, color_detections, rgb_image.shape[:2]
        )

        if color_detections:
            print(f"[YOLODetector] Color found: {[d['category'] for d in color_detections]}")
        if yolo_detections:
            print(f"[YOLODetector] YOLO found: {[d['category'] for d in yolo_detections]}")
        if detections:
            print(f"[YOLODetector] Merged: {[d['category'] for d in detections]}")

        # Debug: save debug image every 50 frames if color detection failed
        if not color_detections and yolo_detections:
            self._save_debug_image(rgb_image)

        # 4. VLM fallback if both YOLO and color failed
        if not detections and self._vlm_detector is not None:
            self._yolo_failed_count += 1
            print("[YOLODetector] YOLO + color both failed, trying VLM fallback...")
            vlm_detections = self._vlm_detector.detect(rgb_image)
            if vlm_detections:
                print(f"[YOLODetector] VLM detected {len(vlm_detections)} objects: "
                      f"{[d['category'] for d in vlm_detections]}")
                for det in vlm_detections:
                    det["mask"] = self._bbox_to_mask(det["bbox"], rgb_image.shape[:2])
                    ys, xs = np.where(det["mask"])
                    if len(xs) > 0:
                        step = max(1, len(xs) // 100)
                        det["mask_x"] = xs[::step].tolist()
                        det["mask_y"] = ys[::step].tolist()
                detections = vlm_detections

        if camera_intrinsics is None:
            fx = fy = self._estimate_focal_length(rgb_image.shape)
            cx = rgb_image.shape[1] / 2
            cy = rgb_image.shape[0] / 2
        else:
            fx, fy, cx, cy = camera_intrinsics

        for det in detections:
            mask = det["mask"]
            if mask is not None and mask.any():
                masked_depth = depth_image[mask]
                # 过滤无效深度：<=0 或 >2.5m（天空/背景大值会污染坐标）
                valid = masked_depth[(masked_depth > 0.05) & (masked_depth < 2.5)]
                # 有效深度像素占比过低 -> 该检测不可靠，丢弃（返回 None 由调用方跳过）
                ratio = len(valid) / max(masked_depth.size, 1)
                if ratio < 0.15:
                    det["x"] = det["y"] = det["z"] = 0.0
                    det["_invalid"] = True
                    continue
                # 顶面定位：朝下相机下物体顶面最高点 = 深度最小像素。
                # 用 mask 内深度 <= min+3cm 的子集（顶面区域）求质心与深度，
                # 避免斜视时全 mask 质心/中位数偏到侧面造成 0.1-0.2m 偏差。
                z_min = float(np.min(valid))
                top_region = mask & (depth_image >= z_min - 0.005) & (depth_image <= z_min + 0.03)
                if not top_region.any():
                    top_region = mask
                tys, txs = np.where(top_region)
                px = float(np.mean(txs))
                py = float(np.mean(tys))
                top_depth = depth_image[top_region]
                depth = float(np.median(top_depth))
                # 深度过近(<0.20m)：机械臂自身部件（相机贴近夹爪），丢弃
                if depth < 0.20:
                    det["x"] = det["y"] = det["z"] = 0.0
                    det["_invalid"] = True
                    continue
                det["x"] = float((px - cx) * depth / fx)
                det["y"] = float((py - cy) * depth / fy)
                det["z"] = float(depth)
                ys, xs = np.where(mask)
                x1, x2 = xs.min(), xs.max()
                y1, y2 = ys.min(), ys.max()
                if depth > 0:
                    det["size_x"] = float((x2 - x1) * depth / fx)
                    det["size_y"] = float((y2 - y1) * depth / fy)
                    det["size_z"] = float(det["size_x"])
                else:
                    det["size_x"] = det["size_y"] = det["size_z"] = 0.0
            else:
                det["x"] = det["y"] = det["z"] = 0.0
                det["size_x"] = det["size_y"] = det["size_z"] = 0.0

        return detections

    def _save_debug_image(self, rgb_image):
        """Save debug images to help diagnose color detection failures"""
        self._debug_frame_count += 1
        if self._debug_frame_count % 50 == 1:
            try:
                hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
                # Sample the center region of the image (where objects are)
                h_center = hsv.shape[0] // 2
                w_center = hsv.shape[1] // 2
                roi = hsv[h_center-50:h_center+50, w_center-100:w_center+100]
                h_mean = int(np.mean(roi[:, :, 0]))
                s_mean = int(np.mean(roi[:, :, 1]))
                v_mean = int(np.mean(roi[:, :, 2]))
                print(f"[YOLODetector] Debug: center region HSV mean = H:{h_mean} S:{s_mean} V:{v_mean}")
                print(f"[YOLODetector] Debug: blue range H:90-135 S:60-255 V:50-255")
                print(f"[YOLODetector] Debug: H in range: {90 <= h_mean <= 135}, S in range: {60 <= s_mean <= 255}, V in range: {50 <= v_mean <= 255}")
                
                # Also sample the actual object regions from YOLO bboxes
                # This would require the bboxes but we don't have them here
                # Save a debug image
                debug_dir = tempfile.gettempdir()
                cv2.imwrite(os.path.join(debug_dir, "color_debug_rgb.png"), cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(debug_dir, "color_debug_hsv_h.png"), hsv[:, :, 0])
                cv2.imwrite(os.path.join(debug_dir, "color_debug_hsv_s.png"), hsv[:, :, 1])
                cv2.imwrite(os.path.join(debug_dir, "color_debug_hsv_v.png"), hsv[:, :, 2])
                print(f"[YOLODetector] Debug: saved debug images to {debug_dir}/color_debug_*.png")
            except Exception as e:
                print(f"[YOLODetector] Debug save failed: {e}")

    def _merge_detections(self, yolo_dets, color_dets, img_shape):
        """Merge YOLO and color-based detections.

        Color labels are more accurate for simulated objects, so they
        override YOLO labels for overlapping bounding boxes.
        """
        if not yolo_dets and not color_dets:
            return []
        if not yolo_dets:
            return color_dets
        if not color_dets:
            return yolo_dets

        merged = list(color_dets)
        used_yolo = set()

        for ci, color_det in enumerate(color_dets):
            cb = color_det["bbox"]
            cb_area = (cb[2] - cb[0]) * (cb[3] - cb[1])

            for yi, yolo_det in enumerate(yolo_dets):
                if yi in used_yolo:
                    continue
                yb = yolo_det["bbox"]

                ix1 = max(cb[0], yb[0])
                iy1 = max(cb[1], yb[1])
                ix2 = min(cb[2], yb[2])
                iy2 = min(cb[3], yb[3])

                if ix1 < ix2 and iy1 < iy2:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    yb_area = (yb[2] - yb[0]) * (yb[3] - yb[1])
                    iou = inter_area / max(cb_area + yb_area - inter_area, 1)

                    if iou > 0.15:
                        merged[ci]["mask"] = yolo_det.get("mask", color_det.get("mask"))
                        merged[ci]["mask_x"] = yolo_det.get("mask_x", color_det.get("mask_x"))
                        merged[ci]["mask_y"] = yolo_det.get("mask_y", color_det.get("mask_y"))
                        merged[ci]["confidence"] = max(
                            color_det.get("confidence", 0.6),
                            yolo_det.get("confidence", 0.0),
                        )
                        used_yolo.add(yi)
                        print(f"[merge] YOLO '{yolo_det['category']}' -> "
                              f"color '{color_det['category']}' (IoU={iou:.2f})")
                        break

        for yi, yolo_det in enumerate(yolo_dets):
            if yi not in used_yolo:
                merged.append(yolo_det)

        return merged

    def _bbox_to_mask(self, bbox, img_shape):
        """Convert bounding box to boolean mask"""
        mask = np.zeros(img_shape[:2], dtype=bool)
        x1, y1, x2, y2 = bbox
        mask[y1:y2, x1:x2] = True
        return mask

    @staticmethod
    def _bbox_iou(a, b):
        """IoU of two bboxes [x1,y1,x2,y2]"""
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (area_a + area_b - inter)

    def _color_based_detection(self, rgb_image):
        """HSV color-based object detection

        Detects objects by color segmentation.
        Used alongside YOLO because MuJoCo geometries are misclassified.
        """
        detections = []
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

        for color_name, color_range in self.COLOR_RANGES.items():
            if "lower1" in color_range:
                mask1 = cv2.inRange(hsv, color_range["lower1"], color_range["upper1"])
                mask2 = cv2.inRange(hsv, color_range["lower2"], color_range["upper2"])
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                mask = cv2.inRange(hsv, color_range["lower"], color_range["upper"])

            # Lighter morphological operations (smaller kernel)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 100:  # Lower threshold for small objects
                    continue

                mask_bool = np.zeros(rgb_image.shape[:2], dtype=np.uint8)
                cv2.drawContours(mask_bool, [contour], -1, 1, -1)
                mask_bool = mask_bool.astype(bool)

                x, y, w, h = cv2.boundingRect(contour)

                ys, xs = np.where(mask_bool)
                if len(xs) == 0:
                    continue
                step = max(1, len(xs) // 100)
                mask_x = xs[::step].tolist()
                mask_y = ys[::step].tolist()

                detections.append({
                    "category": color_range["label"],
                    "confidence": 0.6,
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "mask": mask_bool,
                    "mask_x": mask_x,
                    "mask_y": mask_y,
                    "area": area,
                })

        # IoU 去重：同一物体（含阴影/反光）可能命中多个颜色范围产生重复检测，
        # 重叠的只保留面积最大的轮廓（物体主体 > 阴影）
        detections.sort(key=lambda d: d.get("area", 0), reverse=True)
        deduped = []
        for d in detections:
            dup = False
            for m in deduped:
                if self._bbox_iou(d["bbox"], m["bbox"]) > 0.3:
                    dup = True
                    break
            if not dup:
                deduped.append(d)
        return deduped

    def _estimate_focal_length(self, img_shape):
        """Estimate focal length from image size and default FOV"""
        fovy = 45
        h = img_shape[0]
        fy = h / (2 * np.tan(np.radians(fovy) / 2))
        return fy

    def generate_scene_description(self, detections):
        """Generate scene text description"""
        if not detections:
            return "No objects detected on the table."

        descriptions = []
        for det in detections:
            desc = f"{det['category']}"
            if "x" in det:
                desc += f" (position: {det['x']:.2f}, {det['y']:.2f}, {det['z']:.2f}m)"
            descriptions.append(desc)

        return "Objects detected on table: " + ", ".join(descriptions) + "."
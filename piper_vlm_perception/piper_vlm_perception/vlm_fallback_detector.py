#!/usr/bin/env python3
"""VLM 后备检测器

当 YOLO 无法检测到物体时，将图像发送给 Qwen-VL 进行识别和定位。
Qwen-VL 支持输出边界框坐标（归一化 0-1000），可用于替代 YOLO 的检测结果。

流程:
  1. 将 RGB 图像 base64 编码
  2. 发送给 Qwen-VL，prompt 要求输出 JSON 格式的物体列表 + bbox
  3. 解析返回结果，将归一化坐标转换为像素坐标
  4. 生成与 YOLODetector.detect() 兼容的检测结果
"""
import base64
import json
import re
import numpy as np
import cv2
import requests


class VLMFallbackDetector:
    """VLM 后备检测器 - 使用 Qwen-VL 进行物体检测和定位"""

    def __init__(self, api_key, api_url, model="qwen-vl-max"):
        self.api_key = api_key
        self.api_url = api_url
        self.model = model
        self.timeout = 15  # 秒

    def detect(self, rgb_image, target_hint=None):
        """使用 VLM 检测图像中的物体并返回边界框

        Args:
            rgb_image: RGB 图像 (H, W, 3)
            target_hint: 可选，提示 VLM 查找特定物体

        Returns:
            list of dict: 与 YOLODetector.detect() 兼容的检测结果
                - category: 类别名称
                - confidence: 置信度 (VLM 固定为 0.7)
                - bbox: 边界框 [x1, y1, x2, y2] 像素坐标
                - mask: 分割掩码 (None, 由调用方用 bbox 生成)
                - mask_x, mask_y: 空 (由调用方填充)
        """
        h, w = rgb_image.shape[:2]

        # 1. 编码图像
        img_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buffer).decode("utf-8")

        # 2. 构建 prompt
        if target_hint:
            prompt_text = (
                f"Look at this image from a robot's overhead camera. "
                f"Find the {target_hint} and any other objects on the table. "
                f"For each object, provide its name and bounding box. "
                f"Return ONLY a JSON array, no other text. "
                f'Format: [{{"name": "object_name", "bbox": [x1, y1, x2, y2]}}] '
                f"where coordinates are in 0-1000 range relative to image size."
            )
        else:
            prompt_text = (
                "Look at this image from a robot's overhead camera viewing a tabletop. "
                "Identify ALL objects visible on the table. "
                "For each object, provide its name and bounding box. "
                "Return ONLY a JSON array, no other text. "
                'Format: [{"name": "object_name", "bbox": [x1, y1, x2, y2]}] '
                "where coordinates are in 0-1000 range relative to image size."
            )

        # 3. 调用 VLM API
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
            "temperature": 0.1,  # 低温度保证输出稳定
            "max_tokens": 500,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            resp = requests.post(
                self.api_url, json=payload, headers=headers, timeout=self.timeout
            )
            resp.raise_for_status()
            result = resp.json()
            text = result["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[VLM Fallback] API call failed: {e}")
            return []

        # 4. 解析 VLM 返回的 JSON
        detections = self._parse_vlm_response(text, w, h)
        return detections

    def _parse_vlm_response(self, text, img_w, img_h):
        """解析 VLM 返回的文本，提取物体和边界框

        Qwen-VL 返回的坐标可能是:
        - JSON 数组: [{"name": "bottle", "bbox": [x1,y1,x2,y2]}]
        - 带 <box> 标签: <box>(x1,y1),(x2,y2)</box>
        - 混合格式
        """
        detections = []

        # 尝试方法1: 直接解析 JSON
        json_objects = self._extract_json(text)
        for obj in json_objects:
            if "name" in obj and "bbox" in obj:
                bbox_norm = obj["bbox"]
                if len(bbox_norm) == 4:
                    # Qwen-VL 使用 0-1000 归一化坐标
                    x1 = int(bbox_norm[0] / 1000.0 * img_w)
                    y1 = int(bbox_norm[1] / 1000.0 * img_h)
                    x2 = int(bbox_norm[2] / 1000.0 * img_w)
                    y2 = int(bbox_norm[3] / 1000.0 * img_h)
                    # 确保坐标在图像范围内
                    x1 = max(0, min(x1, img_w - 1))
                    y1 = max(0, min(y1, img_h - 1))
                    x2 = max(0, min(x2, img_w - 1))
                    y2 = max(0, min(y2, img_h - 1))
                    if x2 > x1 and y2 > y1:
                        detections.append({
                            "category": obj["name"].lower().strip(),
                            "confidence": 0.7,
                            "bbox": [x1, y1, x2, y2],
                            "mask": None,
                            "mask_x": [],
                            "mask_y": [],
                        })

        # 尝试方法2: 解析 <box> 标签格式
        if not detections:
            box_pattern = r'<box>\s*\(?\s*(\d+)\s*,\s*(\d+)\s*\)?\s*,?\s*\(?\s*(\d+)\s*,\s*(\d+)\s*\)?\s*</box>'
            name_pattern = r'<ref>(.*?)</ref>'
            box_matches = re.findall(box_pattern, text)
            name_matches = re.findall(name_pattern, text)
            for i, box_m in enumerate(box_matches):
                x1 = int(int(box_m[0]) / 1000.0 * img_w)
                y1 = int(int(box_m[1]) / 1000.0 * img_h)
                x2 = int(int(box_m[2]) / 1000.0 * img_w)
                y2 = int(int(box_m[3]) / 1000.0 * img_h)
                x1 = max(0, min(x1, img_w - 1))
                y1 = max(0, min(y1, img_h - 1))
                x2 = max(0, min(x2, img_w - 1))
                y2 = max(0, min(y2, img_h - 1))
                name = name_matches[i] if i < len(name_matches) else f"object_{i}"
                if x2 > x1 and y2 > y1:
                    detections.append({
                        "category": name.lower().strip(),
                        "confidence": 0.7,
                        "bbox": [x1, y1, x2, y2],
                        "mask": None,
                        "mask_x": [],
                        "mask_y": [],
                    })

        # 尝试方法3: 解析裸坐标格式 (x1,y1),(x2,y2)
        if not detections:
            coord_pattern = r'\(?\s*(\d+)\s*,\s*(\d+)\s*\)?\s*,?\s*\(?\s*(\d+)\s*,\s*(\d+)\s*\)?'
            matches = re.findall(coord_pattern, text)
            # 尝试将成对的坐标解释为 bbox
            for i in range(0, len(matches) - 1, 2):
                m = matches[i]
                x1 = int(int(m[0]) / 1000.0 * img_w)
                y1 = int(int(m[1]) / 1000.0 * img_h)
                x2 = int(int(m[2]) / 1000.0 * img_w)
                y2 = int(int(m[3]) / 1000.0 * img_h)
                x1 = max(0, min(x1, img_w - 1))
                y1 = max(0, min(y1, img_h - 1))
                x2 = max(0, min(x2, img_w - 1))
                y2 = max(0, min(y2, img_h - 1))
                if x2 > x1 and y2 > y1 and (x2 - x1) > 10 and (y2 - y1) > 10:
                    detections.append({
                        "category": f"object_{i//2}",
                        "confidence": 0.6,
                        "bbox": [x1, y1, x2, y2],
                        "mask": None,
                        "mask_x": [],
                        "mask_y": [],
                    })

        return detections

    def _extract_json(self, text):
        """从文本中提取 JSON 数组或对象"""
        results = []
        # 尝试直接解析
        text = text.strip()
        # 去掉 markdown 代码块
        if text.startswith("```"):
            text = re.sub(r'^```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```$', '', text)
            text = text.strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                results = parsed
            elif isinstance(parsed, dict):
                results = [parsed]
        except json.JSONDecodeError:
            # 尝试提取 JSON 数组
            arr_match = re.search(r'\[.*?\]', text, re.DOTALL)
            if arr_match:
                try:
                    results = json.loads(arr_match.group())
                except json.JSONDecodeError:
                    pass
            # 尝试提取单个 JSON 对象
            if not results:
                obj_match = re.search(r'\{.*?\}', text, re.DOTALL)
                if obj_match:
                    try:
                        obj = json.loads(obj_match.group())
                        results = [obj]
                    except json.JSONDecodeError:
                        pass
        return results

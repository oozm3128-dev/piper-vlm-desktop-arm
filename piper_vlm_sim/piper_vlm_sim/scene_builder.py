#!/usr/bin/env python3
"""MuJoCo 仿真场景构建器

动态生成包含 Piper 机械臂、桌面、可抓取物体和相机的 MJCF 场景。
物体形状模拟 COCO 数据集中的常见类别（瓶子、杯子、苹果等），
便于 YOLO 检测器识别。
"""
import os
import xml.etree.ElementTree as ET
from ament_index_python.packages import get_package_share_directory


class SceneBuilder:
    """构建 MuJoCo 仿真场景"""

    # 桌面高度（桌面顶部 z 坐标）
    TABLE_TOP_Z = 0.752

    def __init__(self):
        piper_desc_dir = get_package_share_directory("piper_description")
        self.piper_xml_path = os.path.join(
            piper_desc_dir, "mujoco_model", "piper_description.xml"
        )
        self.mesh_dir = os.path.join(piper_desc_dir, "mujoco_model")

    def build_scene_xml(self, add_table=True, add_objects=True, add_camera=True):
        """生成完整的场景 XML 字符串"""
        with open(self.piper_xml_path, "r") as f:
            piper_xml = f.read()

        piper_root = ET.fromstring(piper_xml)
        scene_root = ET.Element("mujoco", {"model": "piper_vlm_scene"})

        # compiler
        ET.SubElement(scene_root, "compiler", {
            "angle": "radian",
            "meshdir": self.mesh_dir,
        })
        # size
        ET.SubElement(scene_root, "size", {"njmax": "1000", "nconmax": "200"})
        # option
        ET.SubElement(scene_root, "option", {
            "timestep": "0.002", "gravity": "0 0 -9.81",
        })

        # visual
        visual = ET.SubElement(scene_root, "visual")
        ET.SubElement(visual, "headlight", {
            "diffuse": "0.6 0.6 0.6", "ambient": "0.3 0.3 0.3", "specular": "0 0 0",
        })
        ET.SubElement(visual, "rgba", {"haze": "0.8 0.9 1.0 1"})
        ET.SubElement(visual, "global", {"azimuth": "120", "elevation": "-20"})

        # asset
        asset = ET.SubElement(scene_root, "asset")
        for mesh in piper_root.findall(".//asset/mesh"):
            asset.append(mesh)
        ET.SubElement(asset, "texture", {
            "name": "grid", "type": "2d", "builtin": "checker",
            "width": "512", "height": "512",
            "rgb1": "0.2 0.3 0.4", "rgb2": "0.3 0.4 0.5",
        })
        ET.SubElement(asset, "material", {"name": "table_mat", "texture": "grid", "texrepeat": "5 5"})
        # 物体材质 - 使用更真实的颜色
        ET.SubElement(asset, "material", {"name": "mat_bottle", "rgba": "0.1 0.5 0.9 1"})      # 蓝色瓶子
        ET.SubElement(asset, "material", {"name": "mat_cup", "rgba": "0.9 0.9 0.9 1"})         # 白色杯子
        ET.SubElement(asset, "material", {"name": "mat_can", "rgba": "0.8 0.1 0.1 1"})         # 红色罐子
        ET.SubElement(asset, "material", {"name": "mat_apple", "rgba": "0.9 0.2 0.2 1"})       # 红色苹果
        ET.SubElement(asset, "material", {"name": "mat_banana", "rgba": "0.95 0.85 0.2 1"})    # 黄色香蕉
        ET.SubElement(asset, "material", {"name": "mat_book", "rgba": "0.2 0.3 0.8 1"})        # 蓝色书

        # worldbody
        worldbody = ET.SubElement(scene_root, "worldbody")

        # 光源
        ET.SubElement(worldbody, "light", {
            "name": "spotlight", "pos": "0.5 -0.5 2.0", "dir": "0 0 -1",
            "directional": "true", "diffuse": "0.8 0.8 0.8",
        })
        # 地面
        ET.SubElement(worldbody, "geom", {
            "name": "floor", "type": "plane", "pos": "0 0 0",
            "size": "0 0 0.05", "material": "table_mat",
        })

        # 桌面
        if add_table:
            ET.SubElement(worldbody, "geom", {
                "name": "table", "type": "box", "pos": "0.45 0 0.375",
                "size": "0.50 0.5 0.375", "rgba": "0.5 0.35 0.2 1",
            })
            ET.SubElement(worldbody, "geom", {
                "name": "table_top", "type": "box", "pos": "0.45 0 0.751",
                "size": "0.50 0.5 0.001", "rgba": "0.6 0.45 0.3 1",
                "friction": "1.2 0.005 0.0001",
            })

        # 可抓取物体 - 模拟 COCO 类别形状
        if add_objects:
            self._add_coco_objects(worldbody)

        # 相机
        if add_camera:
            ET.SubElement(worldbody, "camera", {
                "name": "overhead_camera", "pos": "0.15 0.1 1.25",
                "quat": "1 0 0 0", "fovy": "100",
            })
            ET.SubElement(worldbody, "camera", {
                "name": "side_camera", "pos": "0.0 -0.8 1.0",
                "quat": "0.9 0 0.4 0", "fovy": "45",
            })
            # viewer_camera: matches MuJoCo default viewer perspective
            ET.SubElement(worldbody, "camera", {
                "name": "viewer_camera",
                "pos": "1.000 -1.000 1.200",
                "quat": "0.2466 -0.1412 0.4764 -0.8320",
                "fovy": "45",
            })

        # 从 piper_description 复制机械臂 body
        # 将机械臂放在底座上，使其基座与桌面齐平
        piper_worldbody = piper_root.find("worldbody")
        if piper_worldbody is not None:
            # 添加底座支撑（视觉用，从地面到桌面高度）
            ET.SubElement(worldbody, "geom", {
                "name": "arm_pedestal", "type": "box",
                "pos": f"0 0 {self.TABLE_TOP_Z / 2}",
                "size": f"0.08 0.08 {self.TABLE_TOP_Z / 2}",
                "rgba": "0.3 0.3 0.3 1",
            })
            # 将机械臂放在一个 body 中，位置在桌面高度
            arm_body = ET.SubElement(worldbody, "body", {
                "name": "piper_arm_base",
                "pos": f"0 0 {self.TABLE_TOP_Z}",
            })
            for child in piper_worldbody:
                arm_body.append(child)

            # Attach ee_camera to link6 (eye-in-hand) for end-effector vision
            if add_camera:
                self._attach_ee_camera(arm_body)

            # 给 link7/link8 添加 box 夹持面（真实物理抓取关键）
            # 原始手指 mesh 太厚（夹持方向 81mm），张开时互相穿透，
            # 且接触面是 STL 曲面，无法稳定夹持。改为：
            #   mesh 仅视觉（contype=0），box 作为真实碰撞夹持面。
            self._add_gripper_fingers(arm_body)

        # actuator
        piper_actuator = piper_root.find("actuator")
        if piper_actuator is not None:
            actuator = ET.SubElement(scene_root, "actuator")
            for child in piper_actuator:
                actuator.append(child)

        ET.indent(scene_root, space="  ")
        xml_str = ET.tostring(scene_root, encoding="unicode", method="xml")
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + xml_str

    def _add_gripper_fingers(self, arm_body):
        """修改 link7/link8：mesh 仅视觉，添加 box 夹持面

        link7 body 局部坐标：局部 y 轴 -> 世界 -z（竖直），局部 z 轴 -> 世界 -y。
        - link7 在瓶子 -y 侧，夹持面面向 +y（世界），即局部 z 最小端面
        - link8 在瓶子 +y 侧，夹持面面向 -y（世界），即局部 z 最大端面
        box 参数：中心局部 (0, 0, ±0.028)，size (0.012, 0.030, 0.010)
        外表面：link7 世界 y = body_y + 0.038，link8 世界 y = body_y - 0.038
        闭合后两表面间距 52mm，压住直径 48mm 瓶子（压入 4mm）。
        """
        for body in arm_body.iter("body"):
            name = body.get("name", "")
            if name not in ("link7", "link8"):
                continue
            # 1. mesh geom 设为仅视觉
            for g in body.iter("geom"):
                g.set("contype", "0")
                g.set("conaffinity", "0")
            # 2. 添加 box 夹持面
            # 手指行程 35mm < 瓶子直径 48mm，pad 伸出量必须 < 0.012
            # （张开时 pad 表面距瓶面 2mm 不碰，闭合时压入瓶身）
            # NOTE: link7 局部 z 轴 -> 世界 -y，link8 局部 z 轴 -> 世界 +y（方向相反）。
            # 两个 pad 都设在局部 z=-0.002，使夹持面朝瓶子内侧。
            if name == "link7":
                pos = "0 0 -0.002"
            else:
                pos = "0 0 -0.002"
            ET.SubElement(body, "geom", {
                "name": f"{name}_pad",
                "type": "box",
                "pos": pos,
                "size": "0.012 0.055 0.004",
                "rgba": "0.9 0.5 0.2 1",
                "friction": "2.0 0.005 0.0001",
                "contype": "1",
                "conaffinity": "1",
            })

    def _add_coco_objects(self, worldbody):
        """添加模拟 COCO 类别的物体

        使用组合几何体模拟瓶子、杯子、苹果等形状，
        使 YOLO 检测器更容易识别。
        """
        tz = self.TABLE_TOP_Z

        # 1. 瓶子 (bottle) - 圆柱体身 + 小圆柱体颈
        bottle = ET.SubElement(worldbody, "body", {
            "name": "bottle", "pos": f"0.05 -0.15 {tz + 0.06}",
        })
        ET.SubElement(bottle, "freejoint", {"name": "bottle_joint"})
        # 瓶身
        ET.SubElement(bottle, "geom", {
            "name": "bottle_body", "type": "cylinder",
            "pos": "0 0 0", "size": "0.024 0.06",
            "material": "mat_bottle",
            "density": "150",
            "friction": "1.2 0.005 0.0001",
        })
        # 瓶颈
        ET.SubElement(bottle, "geom", {
            "name": "bottle_neck", "type": "cylinder",
            "pos": "0 0 0.075", "size": "0.010 0.015",
            "material": "mat_bottle",
            "density": "150",
            "friction": "1.2 0.005 0.0001",
        })

        # 2. 杯子 (cup) - 短粗圆柱体
        cup = ET.SubElement(worldbody, "body", {
            "name": "cup", "pos": f"0.05 0.15 {tz + 0.04}",
        })
        ET.SubElement(cup, "freejoint", {"name": "cup_joint"})
        ET.SubElement(cup, "geom", {
            "name": "cup_body", "type": "cylinder",
            "pos": "0 0 0", "size": "0.024 0.04",
            "material": "mat_cup",
            "friction": "1.2 0.005 0.0001",
        })

        # 3. 苹果 (apple) - 球体
        apple = ET.SubElement(worldbody, "body", {
            "name": "apple", "pos": f"0.28 -0.15 {tz + 0.035}",
        })
        ET.SubElement(apple, "freejoint", {"name": "apple_joint"})
        ET.SubElement(apple, "geom", {
            "name": "apple_body", "type": "sphere",
            "pos": "0 0 0", "size": "0.024",
            "material": "mat_apple",
            "friction": "1.2 0.005 0.0001",
        })

        # 4. 罐子 (can) - 短圆柱体
        can = ET.SubElement(worldbody, "body", {
            "name": "can", "pos": f"0.28 0.15 {tz + 0.05}",
        })
        ET.SubElement(can, "freejoint", {"name": "can_joint"})
        ET.SubElement(can, "geom", {
            "name": "can_body", "type": "cylinder",
            "pos": "0 0 0", "size": "0.022 0.05",
            "material": "mat_can",
            "friction": "1.2 0.005 0.0001",
        })

        # 5. 书 (book) - 扁平长方体
        book = ET.SubElement(worldbody, "body", {
            "name": "book", "pos": f"-0.10 0.35 {tz + 0.015}",
        })
        ET.SubElement(book, "freejoint", {"name": "book_joint"})
        ET.SubElement(book, "geom", {
            "name": "book_body", "type": "box",
            "pos": "0 0 0", "size": "0.06 0.08 0.015",
            "material": "mat_book",
            "friction": "1.2 0.005 0.0001",
        })

        # 6. red ball - sphere for place testing
        red_ball = ET.SubElement(worldbody, "body", {
            "name": "red_ball", "pos": f"0.15 0.35 {tz + 0.035}",
        })
        ET.SubElement(red_ball, "freejoint", {"name": "red_ball_joint"})
        ET.SubElement(red_ball, "geom", {
            "name": "red_ball_body", "type": "sphere",
            "pos": "0 0 0", "size": "0.024",
            "rgba": "0.95 0.15 0.1 1",
            "friction": "1.2 0.005 0.0001",
        })

    def _find_body_by_name(self, element, name):
        """Recursively find a body element by name in XML tree"""
        if element.tag == "body" and element.get("name") == name:
            return element
        for child in element:
            result = self._find_body_by_name(child, name)
            if result is not None:
                return result
        return None

    def _attach_ee_camera(self, arm_base_body):
        """Attach eye-in-hand camera to the end-effector (link6) body

        The camera is mounted on link6, offset forward toward the gripper
        and slightly downward, looking along the gripper approach direction.
        Also adds a visual camera model (small box + lens cone) to show
        the camera position and orientation in the MuJoCo viewer.
        """
        link6 = self._find_body_by_name(arm_base_body, "link6")
        if link6 is None:
            print("[SceneBuilder] WARNING: link6 body not found, ee_camera not attached")
            return

        # Camera offset from link6 origin:
        #   x=0.06 forward (toward gripper), z=-0.03 down
        # Quaternion: rotate 90 deg around X to look downward (along world -Z)
        ET.SubElement(link6, "camera", {
            "name": "ee_camera",
            "pos": "0.06 0 -0.03",
            "quat": "0 1 0 0",  # 180 deg around X (look +Z, opposite to lens)
            "fovy": "60",  # 60°：正上方视角精度最高（误差 ~1.5cm），扫描网格补偿视野
        })

        # Visual camera model: small box (camera body) + cone (lens)
        # Camera body - bright green to stand out
        ET.SubElement(link6, "geom", {
            "name": "ee_camera_body",
            "type": "box",
            "pos": "0.06 0 -0.03",
            "size": "0.015 0.008 0.006",
            "rgba": "0.2 0.9 0.3 0.9",  # bright green, semi-transparent
            "mass": "0",
        })
        # Lens cone pointing downward (toward -Z in world frame)
        # The lens is offset slightly below the camera body
        ET.SubElement(link6, "geom", {
            "name": "ee_camera_lens",
            "type": "cylinder",
            "pos": "0.06 0 -0.04",
            "size": "0.004 0.008",
            "rgba": "0.1 0.1 0.1 1",  # dark lens
            "mass": "0",
        })
        # Direction indicator: small red arrow pointing down (simplified as a thin box)
        ET.SubElement(link6, "geom", {
            "name": "ee_camera_dir",
            "type": "box",
            "pos": "0.06 0 -0.05",
            "size": "0.002 0.002 0.008",
            "rgba": "1.0 0.2 0.2 1",  # red direction indicator
            "mass": "0",
        })
        print("[SceneBuilder] End-effector camera 'ee_camera' attached to link6 (with visual model)")

    def create_scene_file(self, **kwargs):
        """生成场景文件并返回路径"""
        xml_str = self.build_scene_xml(**kwargs)
        scene_path = os.path.join(self.mesh_dir, "piper_vlm_scene.xml")
        with open(scene_path, "w") as f:
            f.write(xml_str)
        return scene_path

    def get_object_positions(self):
        """返回场景中物体的初始位置"""
        tz = self.TABLE_TOP_Z
        return {
            "bottle": {"pos": [0.25, -0.10, tz + 0.06], "size": [0.07, 0.07, 0.15]},
            "cup": {"pos": [0.25, 0.10, tz + 0.04], "size": [0.07, 0.07, 0.08]},
            "apple": {"pos": [0.22, -0.08, tz + 0.035], "size": [0.07, 0.07, 0.07]},
            "can": {"pos": [0.22, 0.08, tz + 0.05], "size": [0.06, 0.06, 0.1]},
            "book": {"pos": [0.28, 0.18, tz + 0.015], "size": [0.12, 0.16, 0.03]},
        "red_ball": {"pos": [0.28, 0.15, tz + 0.035], "size": [0.07, 0.07, 0.07]},
        }

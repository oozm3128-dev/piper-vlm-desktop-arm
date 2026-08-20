# 言出必行 — 基于 VLM 的具身智能桌面机械臂系统

> 说出指令，机械臂必然执行。Language-driven embodied manipulation on the desktop.

本项目是一套**自然语言驱动的桌面机械臂操作**系统：用户用自然语言下达指令（如"抓取红色罐子""把杯子放到原位"），系统通过 **视觉语言大模型（VLM）** 理解任务、**多模态感知** 定位物体、**分层运动控制** 完成抓取与搬运，全过程运行于 **MuJoCo 物理仿真**（可无缝迁移到真机）。

## 系统架构

```
用户自然语言指令
      │
      ▼
┌─────────────────────┐      ┌──────────────────────┐
│   vlm_planner       │◄────►│   piper_vlm_interfaces│  TaskPlan / DetectedObjects3D / SkillResult
│   VLM 任务规划       │      └──────────────────────┘
└─────────┬───────────┘
          │ task_plan
          ▼
┌─────────────────────┐      ┌──────────────────────┐
│   skill_executor    │─────►│   mujoco_sim         │  MuJoCo 物理仿真（Piper 六轴臂 + 桌面场景）
│   技能执行器         │      │   + moveit_bridge    │  MoveIt2 关节规划 + 笛卡尔 IK 直线运动
└─────────────────────┘      └──────────────────────┘
          ▲
          │ detected_objects_3d
┌─────────────────────┐
│   perception        │  YOLO 实例分割 + 深度单应定位 + VLM 视觉兜底
│   多模态感知         │
└─────────────────────┘

┌─────────────────────┐
│   vla_node          │  可选：OpenVLA 视觉动作模型（离线备用技能）
└─────────────────────┘
```

## 包结构

| 包 | 职责 |
|---|---|
| `piper_vlm_interfaces` | 自定义消息/服务（TaskPlan、DetectedObjects3D 等）|
| `piper_vlm_planner` | VLM 任务规划：解析指令 → 生成抓取/移动/放置步骤（Qwen-VL 可选，内置规则回退）|
| `piper_vlm_perception` | 多模态感知：YOLOv8 分割 + 深度图单应定位 + 多视点融合扫描 |
| `piper_vlm_executor` | 技能执行：MoveIt2 接近 + 笛卡尔 IK 下降 + 物理抓取确认 |
| `piper_vlm_sim` | MuJoCo 物理仿真：六轴机械臂、接触驱动抓取、视觉渲染 |
| `piper_vlm_vla` | 可选 OpenVLA 视觉动作模型节点（standby 模式）|
| `piper_vlm_bringup` | 一键启动 + 命令行指令发送 + 控制面板 |

## 核心设计

### 分层运动策略（抓取可靠性关键）
- **接近段**：MoveIt2 关节空间规划（OMPL 绕路穿越可达域）。home 构型末端悬于可达域上方，直线路径必经不可达走廊，必须绕路。
- **下降段**：笛卡尔直线 IK（MuJoCo Jacobian DLS），短路径精确定位、不扫动邻物。
- **俯仰角自适应**（`grasp_strategy.py`）：近处（x≤0.40）垂直朝下；远端（x≥0.50）斜向 150° 插值——真实模型 IK 扫描标定结论。
- **pad 偏移补偿**：斜向抓取时夹爪 pad 相对 link6 前移 `finger_offset·sin(pitch)`，link6 目标反向补偿，避免空抓。
- **物理抓取确认**：MuJoCo 接触检测 + grasp_state 迟滞滤波（连续 5 帧一致才切换 holding），空抓自动加深重试。

### 策略模块化
抓取策略参数与标定结论集中于 `piper_vlm_executor/piper_vlm_executor/grasp_strategy.py`（纯计算、可单测），执行器只做委托调用。

### 通信可靠性
- **指令确认重试**：`send_command` 发布指令后等待 planner 的 `Processing` 确认，超时自动重发（最多 3 次）；planner 侧同指令 10s 窗口去重，重复指令只回确认不重复执行。
- **放置精度**：抓取前位置缓存（`_pre_grasp_pos`），"放回原位"优先使用抓取坐标，避免感知偏差。

### 可选能力
- **VLM 任务规划**：配置 `DASHSCOPE_API_KEY` 后启用 Qwen-VL 视觉语言规划；未配置时使用内置规则回退（感知定位 + 规则解析），系统完整可用。
- **OpenVLA**：配置 `vla_model_path` 加载离线视觉动作模型，standby 模式下由 `/vla_trigger` 激活。

## 环境要求

- Ubuntu 22.04 / WSL2 + ROS 2 Humble
- MoveIt2（MoveGroup / OMPL）
- MuJoCo（`mujoco` Python 包）、`numpy`、`scipy`
- 感知：`ultralytics`（YOLOv8）、OpenCV
- 机械臂模型包：`piper_description`（外部依赖，提供 URDF / MuJoCo 模型）
- 可选：Qwen-VL API key（`DASHSCOPE_API_KEY`）、OpenVLA 模型权重

## 快速开始

```bash
# 1. 构建
cd <workspace>
colcon build --symlink-install
source install/setup.bash

# 2. 启动系统（MuJoCo 仿真 + MoveIt2 + 感知 + 规划 + 执行）
ros2 launch piper_vlm_bringup system_moveit.launch.py use_viewer:=true

# 3. 发送自然语言指令
ros2 run piper_vlm_bringup send_command "抓取红色罐子"
ros2 run piper_vlm_bringup send_command "把罐子放到原位"
```

带 VLM 规划启动（可选）：

```bash
# 先设置 DASHSCOPE_API_KEY 环境变量，节点会自动读取
export DASHSCOPE_API_KEY=your_key_here
ros2 launch piper_vlm_bringup system_moveit.launch.py use_viewer:=true \
    vla_model_path:=/path/to/openvla-7b
```

## 测试

```bash
# 抓取策略单元测试（纯计算，无需 ROS）
python3 piper_vlm_executor/tests/test_grasp_strategy.py
```

## 项目愿景

本项目以"言出必行"为理念——**语言即指令，指令即执行**：从 VLM 理解用户意图，到多模态感知定位目标，再到分层运动控制完成物理操作，形成语言驱动的具身智能完整闭环，为桌面级机械臂操作提供可靠、可扩展、可迁移真机的解决方案。

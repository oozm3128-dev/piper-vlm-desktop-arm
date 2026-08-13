#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓取策略配置模块（独立于 skill_executor 的纯计算层）

集中管理通过真实模型（piper_description mujoco）IK 扫描标定出的
抓取策略参数与几何计算函数：

- ``pick_pitch``        抓取俯仰角自适应（远端 x 需斜向抓取）
- ``approach_z_limit``  接近段可达 z 上限（远端 z clamp 到可达域）
- ``grasp_link6_pose``  pad 偏移补偿（斜向抓取时 pad 相对 link6 前移）
- ``clamp_lift_z``      带物抬升高度 clamp（holding 时 IK 无解区）

所有数值均来自真实模型 mujoco 扫描标定（见各字段注释中的验证结论），
修改参数前请先跑对应位置的 IK 扫描确认可达性。

使用方式（skill_executor.py）：:

    from piper_vlm_executor.grasp_strategy import DEFAULT_STRATEGY, pick_pitch

    self._strategy = DEFAULT_STRATEGY
    pitch = pick_pitch(x, self._strategy)
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GraspStrategyConfig:
    """抓取策略标定参数（真实模型 mujoco IK 扫描结论）。

    全部为不可变配置；如需按物体/场景差异化，可在构造函数传入覆盖。
    """

    # --- pad 几何 ---
    # pad(link8) 相对 link6 沿局部 -z 轴的距离。
    # mujoco 前向运动学实测：pitch=180° 时 pad 在 link6 正下方 0.1358m；
    # pitch=150° 时 pad 前移 finger_offset*sin(150°)≈6.8cm，
    # 必须由 grasp_link6_pose 反向补偿，否则 link6 到位但 pad 错开物体 -> 空抓。
    finger_offset: float = 0.1358

    # --- 俯仰角自适应（pick_pitch）---
    # 抓取目标 x 距离（base_link 系，桌面物体中心）决定抓取俯仰角：
    #   x <= pitch_vertical_x                       -> pi（垂直朝下，已验证稳定）
    #   pitch_vertical_x < x < pitch_oblique_x      -> 线性插值 pi -> pitch_oblique_rad
    #   x >= pitch_oblique_x                        -> pitch_oblique_rad（150°）
    # 扫描结论：x=0.52 的下降目标 z~0.986 处仅 150° 可解（156° 不可解），
    # 因此插值终点取 x=0.50（而非 0.55）。
    pitch_vertical_x: float = 0.40
    pitch_oblique_x: float = 0.50
    pitch_oblique_deg: float = 150.0
    # 超过该 x 已超出已验证可达域（x>0.56），调用方应 WARN（可能仍不可达）。
    pitch_warn_x: float = 0.57

    # --- 接近段可达 z 上限（approach_z_limit）---
    # 桌面物体接近段 link6 可达 z 上限，按 x 线性插值：
    #   x <= z_limit_near_x -> z_limit_near（1.00，近处已验证）
    #   x >= z_limit_far_x  -> z_limit_far （0.96，x=0.52 时 1.002 不可达）
    # 区间外目标（plan 给的抬升高度 1.052 等）会被 clamp 进可达域。
    z_limit_near_x: float = 0.37
    z_limit_far_x: float = 0.52
    z_limit_near: float = 1.00
    z_limit_far: float = 0.96

    # --- 带物抬升 clamp（clamp_lift_z，_execute_move holding 分支）---
    # plan 给的抬升高度（如 1.052）带 attached 物体时 IK 无解；
    # 抓取/抬升实测 0.938 可达。z > lift_warn_z 时 clamp 到 lift_clamp_z。
    lift_warn_z: float = 1.0
    lift_clamp_z: float = 0.938

    @property
    def pitch_oblique_rad(self) -> float:
        """远端固定斜向抓取角的弧度值（2.618 ≈ 150°）。"""
        return math.radians(self.pitch_oblique_deg)


#: 默认标定策略（skill_executor 直接使用）
DEFAULT_STRATEGY = GraspStrategyConfig()


def pick_pitch(x: float, cfg: GraspStrategyConfig = DEFAULT_STRATEGY) -> float:
    """按目标 x 距离计算抓取俯仰角（rad）。

    近处垂直朝下（pi），远端按线性插值过渡到固定斜向角
    （150°），保证下降目标 z~0.986 处可解。
    """
    if x <= cfg.pitch_vertical_x:
        return math.pi
    if x >= cfg.pitch_oblique_x:
        return cfg.pitch_oblique_rad
    t = (x - cfg.pitch_vertical_x) / (cfg.pitch_oblique_x - cfg.pitch_vertical_x)
    return math.pi - t * (math.pi - cfg.pitch_oblique_rad)


def approach_z_limit(x: float, cfg: GraspStrategyConfig = DEFAULT_STRATEGY) -> float:
    """按目标 x 估算接近段 link6 可达 z 上限（sim 系）。

    近处 1.00，远端线性降到 0.96；超出已验证可达域的 x 返回 0.96
    （调用方负责 WARN）。
    """
    if x <= cfg.z_limit_near_x:
        return cfg.z_limit_near
    if x >= cfg.z_limit_far_x:
        return cfg.z_limit_far
    t = (x - cfg.z_limit_near_x) / (cfg.z_limit_far_x - cfg.z_limit_near_x)
    return cfg.z_limit_near - t * (cfg.z_limit_near - cfg.z_limit_far)


def grasp_link6_pose(
    x: float,
    y: float,
    z_pad: float,
    pitch: float,
    cfg: GraspStrategyConfig = DEFAULT_STRATEGY,
) -> tuple[float, float, float]:
    """由 pad 目标世界坐标 (x, y, z_pad) 反推 link6 目标坐标 (lx6, ly6, lz6)。

    实测 pad = link6 + (finger_offset*sin(pitch), 0, finger_offset*cos(pitch))。
    斜向（pitch < pi）时 pad 相对 link6 前移 finger_offset*sin(pitch)，
    若不做补偿，link6 到位但 pad 错开物体（x=0.52/pitch=150° 时 6.8cm）
    -> 空抓。

    垂直（pitch=pi）时退化为 (x, y, z_pad + finger_offset)，与原实现一致。
    """
    off = cfg.finger_offset
    sp = math.sin(pitch)
    cp = math.cos(pitch)
    return (x - off * sp, y, z_pad - off * cp)


def clamp_lift_z(z: float, cfg: GraspStrategyConfig = DEFAULT_STRATEGY) -> float:
    """带物抬升高度 clamp：超过 lift_warn_z 时 clamp 到 lift_clamp_z。"""
    if z > cfg.lift_warn_z:
        return cfg.lift_clamp_z
    return z

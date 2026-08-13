#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""grasp_strategy 远端抓取（x>0.5）边界测试

覆盖：
  A. pick_pitch       远端分区边界 / 左右连续性 / 单调性 / 全区间采样
  B. approach_z_limit 远端上限边界 / 单调性 / 有效范围
  C. grasp_link6_pose 远端斜向 150° 补偿（对照 mujoco 实测）/
                      垂直退化对比 / 补偿量
  D. clamp_lift_z     远端抬升 clamp 边界（含严格大于语义）
  E. 远端完整抓取链    组合场景对照实测日志（x=0.52 远端抓取成功案例）

运行：python3 tests/test_grasp_strategy.py
无第三方依赖；任一组失败退出码 1。
"""
import math
import os
import sys

# 使 import 生效（tests/ 在包外，向上两级找包根）
_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)  # piper_vlm_executor/
sys.path.insert(0, _PKG_ROOT)

from piper_vlm_executor.grasp_strategy import (  # noqa: E402
    DEFAULT_STRATEGY,
    approach_z_limit,
    clamp_lift_z,
    grasp_link6_pose,
    pick_pitch,
)

CFG = DEFAULT_STRATEGY
P150 = math.radians(150.0)
EPS = 1e-9

_failures = []


def _check(name, got, expect, tol=1e-9):
    ok = abs(got - expect) < tol
    if not ok:
        _failures.append(f"{name}: got {got!r}, expect {expect!r}")
    print(f"  {'OK ' if ok else 'FAIL'} {name} = {got}")


def _check_bool(name, cond):
    if not cond:
        _failures.append(f"{name}: condition failed")
    print(f"  {'OK ' if cond else 'FAIL'} {name}")


# ============ A. pick_pitch 远端分区边界 ============
def test_pick_pitch_far_boundaries():
    print("== A. pick_pitch 远端分区边界 ==")
    # A1: x=0.50 是插值终点 / 斜向起点，精确返回 150°
    _check("A1  x=0.50", pick_pitch(0.50), P150)
    # A2: 略超边界仍为 150°
    _check("A2  x=0.50+1e-9", pick_pitch(0.50 + EPS), P150)
    # A3: warn 阈值前（0.55）恒为 150°
    _check("A3  x=0.55", pick_pitch(0.55), P150)
    # A4: warn 阈值处（0.57）函数返回 150°（warn 由调用方负责）
    _check("A4  x=0.57", pick_pitch(0.57), P150)
    # A5: 实测远端（0.60）
    _check("A5  x=0.60", pick_pitch(0.60), P150)
    # A6: 极端远端不崩溃且返回 150°
    _check("A6  x=1.00", pick_pitch(1.00), P150)
    _check("A6b x=10.0", pick_pitch(10.0), P150)
    # A7: 左连续：x->0.50^- 极限与 x=0.50 值一致
    left = pick_pitch(0.50 - 1e-7)
    _check("A7  x->0.50^- 左连续", left, P150, tol=1e-3)
    _check_bool("A7b |左极限-右值|<1e-3", abs(left - P150) < 1e-3)
    # A8: 单调性：近处 pi > 中段 > 远端 150°（非增）
    _check_bool("A8  0.40 > 0.45", pick_pitch(0.40) > pick_pitch(0.45))
    _check_bool("A8b 0.45 > 0.50", pick_pitch(0.45) > pick_pitch(0.50))
    _check_bool("A8c x>=0.50 恒定",
                abs(pick_pitch(0.50) - pick_pitch(0.60)) < 1e-12)
    # A9: 全区间采样 [0.50, 1.00] 步进 0.05，全部 == 150°
    for k in range(11):
        x = 0.50 + 0.05 * k
        _check(f"A9  x={x:.2f}", pick_pitch(x), P150)


# ============ B. approach_z_limit 远端边界 ============
def test_approach_z_limit_far():
    print("== B. approach_z_limit 远端边界 ==")
    # B1: x=0.52 远端上限边界 -> 0.96
    _check("B1  x=0.52", approach_z_limit(0.52), 0.96)
    # B2: 略超边界
    _check("B2  x=0.52+1e-9", approach_z_limit(0.52 + EPS), 0.96)
    # B3: 实测远端
    _check("B3  x=0.60", approach_z_limit(0.60), 0.96)
    # B4: 极端远端
    _check("B4  x=1.00", approach_z_limit(1.00), 0.96)
    # B5: 左连续：x->0.52^- 极限 == 0.96
    left = approach_z_limit(0.52 - 1e-7)
    _check("B5  x->0.52^- 左连续", left, 0.96, tol=1e-3)
    # B6: 单调非增：[0.37, 0.52] 递减，>=0.52 恒定
    _check_bool("B6  0.37 > 0.45", approach_z_limit(0.37) > approach_z_limit(0.45))
    _check_bool("B6b 0.45 > 0.52", approach_z_limit(0.45) > approach_z_limit(0.52))
    _check_bool("B6c x>=0.52 恒定",
                abs(approach_z_limit(0.52) - approach_z_limit(0.60)) < 1e-12)
    # B7: 有效范围：远端任意 x 输出落在 [0.96, 1.00]
    for k in range(11):
        x = 0.50 + 0.05 * k
        v = approach_z_limit(x)
        _check_bool(f"B7  x={x:.2f} z∈[0.96,1.00]", 0.96 <= v <= 1.00)


# ============ C. grasp_link6_pose 远端斜向 ============
def test_grasp_link6_pose_far():
    print("== C. grasp_link6_pose 远端斜向 150° ==")
    off = CFG.finger_offset
    x, y, z_pad = 0.52, 0.15, 0.85
    lx, ly, lz = grasp_link6_pose(x, y, z_pad, P150)
    # C1: link6 x 反向补偿 off*sin(150°) = off*0.5 = 0.0679
    _check("C1  lx6 (0.52-0.0679)", lx, 0.52 - off * 0.5)
    _check("C1b lx6 数值", lx, 0.4521, tol=1e-9)
    # C2: y 不变
    _check("C2  ly6 == y", ly, y)
    # C3: z 补偿 off*cos(150°)（负值 -> 目标升高 0.1176）
    _check("C3  lz6", lz, z_pad - off * math.cos(P150))
    _check("C3b lz6 数值", lz, 0.85 + 0.1358 * math.sqrt(3) / 2, tol=1e-9)
    # C4: 对照 mujoco 实测（远端成功日志 Target: (0.452, 0.150, 0.969)）
    _check("C4  lx6 vs 实测 0.452", lx, 0.452, tol=0.001)
    _check("C4b lz6 vs 实测 0.969", lz, 0.969, tol=0.003)
    # C5: 垂直退化对比：pitch=180° -> (x, y, z_pad+off)
    vx, vy, vz = grasp_link6_pose(x, y, z_pad, math.pi)
    _check("C5  垂直 lx6 == x", vx, x)
    _check("C5b 垂直 lz6 == z+off", vz, z_pad + off)
    # C6: 斜向相对垂直是"缩回"（lx6_oblique < x < lx6_vertical）
    _check_bool("C6  斜向 lx6 < x", lx < x)
    _check_bool("C6b x == 垂直 lx6", vx == x)
    # C7: 补偿量精确 6.79cm（= 0.5 * finger_offset）
    _check("C7  补偿量", x - lx, off * 0.5)
    # C8: 垂直时 z 抬升量 = off
    _check("C8  垂直 z 抬升", vz - z_pad, off)


# ============ D. clamp_lift_z 远端抬升边界 ============
def test_clamp_lift_z_far():
    print("== D. clamp_lift_z 远端抬升边界 ==")
    # D1: plan 典型远端抬升 1.052 -> clamp 0.938
    _check("D1  z=1.052", clamp_lift_z(1.052), 0.938)
    # D2: warn 边界 z=1.0（z>1.0 才 clamp，严格大于）
    _check("D2  z=1.0 不 clamp", clamp_lift_z(1.0), 1.0)
    # D3: 略超边界 -> clamp
    _check("D3  z=1.0+1e-9", clamp_lift_z(1.0 + EPS), 0.938)
    # D4: 等于 clamp 值
    _check("D4  z=0.938", clamp_lift_z(0.938), 0.938)
    # D5: 可达域内不变
    _check("D5  z=0.94", clamp_lift_z(0.94), 0.94)
    # D6: 极端超高 -> clamp（不崩溃）
    _check("D6  z=3.0", clamp_lift_z(3.0), 0.938)


# ============ E. 远端完整抓取链（组合场景） ============
def test_far_grasp_chain():
    print("== E. 远端完整抓取链 (x=0.52, 对照实测日志) ==")
    # 模拟 skill_executor 对远端目标的完整计算：
    # plan: pick(0.52, 0.15, 0.85)；grasp_offset_z=0.06
    x, y, z_pad = 0.52, 0.15, 0.85
    grasp_offset = 0.06
    # E1: 抓取角 = 150°（实测日志: grasp pitch 150 deg）
    pitch = pick_pitch(x)
    _check("E1  pitch==150°", pitch, P150)
    # E2: 接近高度 clamp（实测: approach z clamped 1.048 -> 0.960）
    appr_raw = z_pad + grasp_offset + CFG.finger_offset
    appr = min(appr_raw, approach_z_limit(x))
    _check("E2  appr_raw", appr_raw, 0.85 + 0.06 + 0.1358)
    _check("E2b appr 被 clamp 到 0.96", appr, 0.96)
    # E3: 下降目标 link6（实测: Target (0.452, 0.150, 0.969)）
    lx, ly, lz = grasp_link6_pose(x, y, z_pad, pitch)
    _check("E3  link6 x", lx, 0.452, tol=0.001)
    _check("E3b link6 y", ly, y)
    _check("E3c link6 z", lz, 0.969, tol=0.003)
    # E4: 接近点 -> 下降目标为短程运动（策略设计核心：短路径保持在
    #     可达域内）。远端斜向时接近高度被 clamp 到 0.96，而斜向 150°
    #     补偿要求 link6 在 0.968（略高于接近点），实测日志
    #     0.960 -> 0.969 正是如此且抓取成功——下降段几乎水平。
    dist = math.hypot(lx - x, lz - appr)
    _check_bool("E4  接近->下降短程(<0.1m)", dist < 0.1)
    _check_bool("E4b 下降 z 与接近高度差<2cm", abs(lz - appr) < 0.02)
    # E5: 补偿后 link6 不越过 pad x（始终在物体后方缩回）
    _check_bool("E5  lx < x（缩回补偿）", lx < x)


def main():
    test_pick_pitch_far_boundaries()
    test_approach_z_limit_far()
    test_grasp_link6_pose_far()
    test_clamp_lift_z_far()
    test_far_grasp_chain()
    print()
    if _failures:
        print(f"=== {len(_failures)} FAILURES ===")
        for f in _failures:
            print("  ", f)
        sys.exit(1)
    print("ALL FAR-BOUNDARY TESTS PASSED")


if __name__ == "__main__":
    main()

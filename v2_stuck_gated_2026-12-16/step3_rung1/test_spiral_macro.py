#!/usr/bin/env python3
"""SpiralMacro 几何单测（CPU，无仿真）。"""
import sys
sys.path.insert(0, "/data/coding/dsrl")
import numpy as np
from src.steer_comply.spiral_macro import SpiralMacro, ACTION_POS_SCALE

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


m = SpiralMacro()
try:
    m.next_action()
    check("requires_start", False)
except RuntimeError:
    check("requires_start", True)

m.start()
acts = []
while True:
    a = m.next_action()
    if a is None:
        break
    acts.append(a)
acts = np.array(acts)

check("budget_exact", len(acts) == 96 and m.finished and not m.running,
      f"n={len(acts)}")
check("action_bounds", np.all(np.abs(acts) <= 1.0))
check("dz_constant_press", np.allclose(acts[:, 2], -1e-3 / ACTION_POS_SCALE),
      f"dz={acts[0,2]:.6f}")
check("ori_zero_grip_hold", np.allclose(acts[:, 3:6], 0.0) and np.allclose(acts[:, 6], 0.0))

# Q1.3 修复：过载条件化——f_mean>=f_hi 时该步 dz=0，横向扫描继续
m2 = SpiralMacro()
m2.start()
a_over = m2.next_action(f_mean=30.0)
a_norm = m2.next_action(f_mean=10.0)
check("overload_pause_press", a_over[2] == 0.0 and a_norm[2] < 0
      and not np.allclose(a_over[:2], 0.0), f"dz_over={a_over[2]}, dz_norm={a_norm[2]:.4f}")

# 姿态保持伺服：锚定姿态与当前姿态有偏差时输出非零轴角纠正；一致时输出 0
from robosuite.utils.transform_utils import euler2mat
anchor = euler2mat(np.array([0.0, 0.0, 0.3]))
cur = euler2mat(np.array([0.0, 0.0, 0.0]))
m3 = SpiralMacro()
m3.start(ee_ori_mat=anchor)
a_ori = m3.next_action(ee_ori_mat=cur)
check("ori_hold_corrects", np.linalg.norm(a_ori[3:6]) > 0.01
      and abs(a_ori[3:6] @ np.array([0, 0, 1.0])) > 0, f"ori={a_ori[3:6]}")
a_same = m3.next_action(ee_ori_mat=anchor)
check("ori_hold_zero_when_aligned", np.allclose(a_same[3:6], 0.0, atol=1e-8))
m4 = SpiralMacro()
m4.start()  # 不传姿态锚 → 姿态通道恒 0（向后兼容）
check("ori_hold_off_by_default", np.allclose(m4.next_action()[3:6], 0.0))

# 预算耗尽后的 hold_action：位置零 + 姿态伺服继续
m5 = SpiralMacro(max_steps=2)
m5.start(ee_ori_mat=anchor)
m5.next_action(ee_ori_mat=cur); m5.next_action(ee_ori_mat=cur)
check("budget_exhausted_none", m5.next_action(ee_ori_mat=cur) is None)
h = m5.hold_action(ee_ori_mat=cur)
check("hold_action_ori_servo", np.allclose(h[:3], 0.0) and np.linalg.norm(h[3:6]) > 0.01)

# 累积位移应复现阿基米德螺旋：半径单调增、末端达 r_max
xy = np.cumsum(acts[:, :2] * ACTION_POS_SCALE, axis=0)
r = np.linalg.norm(xy, axis=1)
check("radius_monotone", np.all(np.diff(r) >= -1e-9))
check("radius_reaches_max", abs(r[-1] - 0.012) < 1e-6, f"r_end={r[-1]:.5f}")
# 角速度 20 step/圈 → 96 步 ≈ 4.8 圈；相邻步转角 ≈ omega
dth = np.diff(np.unwrap(np.arctan2(xy[:, 1], xy[:, 0])))
inward = dth[np.abs(dth) < 1.0]  # 排除过零跳变附近
check("omega_consistent", np.allclose(inward, 2 * np.pi / 20.0, atol=1e-6),
      f"median dth={np.median(inward):.6f}")
# 每步横向位移：盘覆盖下界 path_len ≈ π·r²/s ≈ 300mm → ~3.1mm/step 不可避免；
# 断言 < 4mm（OSC 上限 50mm/step，导纳层平滑接触，安全裕度 12x）
step_lat = np.linalg.norm(np.diff(xy, axis=0), axis=1)
check("lateral_step_bounded", step_lat.max() < 4e-3,
      f"max={step_lat.max()*1000:.4f}mm")

n_fail = sum(1 for _, ok, _ in results if not ok)
print(f"\n== {len(results) - n_fail}/{len(results)} PASS ==")
sys.exit(1 if n_fail else 0)

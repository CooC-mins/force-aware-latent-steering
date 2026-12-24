# catastrophic_collision_diagnostic.md — gripper×environment 高能碰撞诊断

日期：2026-12-03 ｜ 数据：正式重评 2000 episodes 逐接触原始数据（离线后处理）

定义：gripper×environment = gripper0* geom × {peg（无名装配结构）, table_collision, floor, mount0_*, robot0_*} 的接触。**不混入 object×peg 主安全指标**（主指标只含 SquareNut×peg）。


baseline episode 峰值分布参考：p95=50.9N, p99=148.4N


## 1. 两方法总体发生率

| 方法 | n | 任一碰撞 episode 率 | 峰值中位 | 峰值p95 | 峰值max | FTI 均值 | >base p95 比例 | >base p99 比例 |
|---|---|---|---|---|---|---|---|---|
| baseline | 1000 | 0.138 | 0.0 | 50.9 | 1156.0 | 5.35 | 0.050 | 0.010 |
| fixed_force_penalty | 1000 | 0.145 | 0.0 | 95.9 | 1406.7 | 12.05 | 0.111 | 0.029 |

## 2. 逐 seed 配对差（ffp − baseline）

| 指标 | diff | seed t 95%CI | 分层 boot 95%CI |
|---|---|---|---|
| ge_flag | +0.0070 | [-0.03, +0.04] | [-0.03, +0.04] |
| ge_peak | +8.2955 | [-3.48, +20.08] | [-0.58, +18.72] |
| ge_fti | +6.7032 | [-5.98, +19.39] | [-2.17, +17.14] |

## 3. 发生的 geom pair（按 max 降序）

| geom1 | geom2 | episodes | steps | median | p95 | max |
|---|---|---|---|---|---|---|
| None | gripper0_hand_collision | 151 | 3430 | 23.841 | 160.103 | 1406.671 |
| table_collision | gripper0_hand_collision | 1 | 30 | 179.894 | 705.929 | 1156.0 |
| robot0_link1_collision | gripper0_finger1_collision | 1 | 5 | 825.208 | 900.07 | 909.119 |
| robot0_link0_collision | gripper0_hand_collision | 1 | 13 | 361.825 | 706.682 | 714.402 |
| None | gripper0_finger1_pad_collision | 13 | 660 | 40.126 | 269.208 | 693.685 |
| None | gripper0_finger2_collision | 57 | 984 | 37.48 | 216.386 | 548.27 |
| robot0_link1_collision | gripper0_finger2_collision | 1 | 3 | 448.97 | 484.267 | 488.189 |
| mount0_pedestal_col | gripper0_hand_collision | 6 | 107 | 51.866 | 235.849 | 276.92 |
| robot0_link2_collision | gripper0_hand_collision | 1 | 7 | 70.039 | 220.68 | 252.103 |
| None | gripper0_finger1_collision | 142 | 2402 | 17.134 | 56.911 | 230.25 |
| table_collision | gripper0_finger2_collision | 4 | 17 | 7.107 | 120.794 | 185.331 |
| table_collision | gripper0_finger1_collision | 6 | 66 | 5.106 | 26.306 | 87.813 |
| None | gripper0_finger2_pad_collision | 2 | 323 | 16.673 | 60.206 | 63.571 |
| robot0_link1_collision | gripper0_hand_collision | 1 | 1 | 56.335 | 56.335 | 56.335 |
| mount0_pedestal_col | gripper0_finger1_collision | 1 | 1 | 42.134 | 42.134 | 42.134 |

## 4. 解读约束

- 这些碰撞是夹爪撞击装配结构/桌面/机械臂自身的**独立失效模式**，与 obj×peg 插入接触无关；
- 即使未来某方法降低插入力，若此类碰撞增加，也不得宣称「整体更安全」；
- 单接触 max 达 1406N（gripper0_hand × peg），量级远超 obj×peg 插入接触（max ~218N）与夹持力（max ~85N）。

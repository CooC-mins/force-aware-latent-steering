# 事件记录：Phase-0 adm 臂运行期断言误触发（2026-12-07 23:10–23:30）

## 现象
全网格 5 lanes 均在 adm10 臂中途崩溃：`AssertionError: Admittance sign violation!`
（s1@27/s2@40/s3@8/s4@47/s5@50 episodes 后）。baseline/stop21/damp21/stop10 四臂
× 5 seeds = 2000 episodes 已完整落盘，不受影响（不使用导纳包装器）。

## 根因
`admittance_wrapper.py` 旧断言：`triggered 步要求 dp_yield·F ≥ −1e−7`。
`dp_yield = −α·dp_inward·n̂ + β·y_old + k·(F−f_th)·n̂` 中包含**衰减排残余** `β·y_old`。
接触法向旋转时（罕见几何情形，约每 30 episodes 一遇），上一方向残留的 y 与
新 F 的点积可合法为负 → 断言误触发。断言本意是防「本步新增顺应修正反向助推」，
误把衰减残余算入。

## 处理（最小改动）
断言收窄为仅检查本步新增修正：`dp_active = dp_yield − β·y_old`，
`assert dp_active·F ≥ −1e−7`（该项恒 ≥ 0，数学上可证）。
**导纳律本身逐位未变**（预注册 §2 的 y=βy+k(F−f_th)n̂、死区、α_block、d_max
均原样），因此：
- 已落盘 2122+ 条 episodes（含 adm10 断点前 122 条、adm15 smoke 10 条）全部有效；
- 断点续跑（resume 机制按 ep_seed 跳过），无需重跑任何 episode。

## 回归
test_action_scaling PASS、test_rng_identity PASS（含 no-op 位透明与 I=0 哈希全等）、
test_admittance_sign 补跑结果见 smoke/sign_test.json。

## 时间线
- 20:47 全网格启动；23:10–23:26 lanes 1–4 陆续崩溃；23:35 定位+修复；
  23:40 5 lanes 重启（剩余 ~1330 episodes，预计 ~01:10 完成）。

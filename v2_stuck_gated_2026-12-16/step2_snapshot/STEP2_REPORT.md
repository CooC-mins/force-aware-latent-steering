# Step 2 报告：WrenchExtractor6D + 卡阻快照题库（v2，2026-12-18 封版）

> 状态：**完成 ✅**（等价单测 5/5 PASS 逐位一致；题库 260 快照校验全过）
> 执行依据：`docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md` §2.2/§4.3（sha256 前16 a576cef4ebe15090）

## 1. 交付物清单

| 文件 | 说明 |
|---|---|
| `src/steer_comply/wrench_6d.py` | WrenchExtractor6D（6D 力螺旋 τ_xyz，bulk frame 路径；exact_contact / wrist_ft_realistic 双模式） |
| `src/steer_comply/snapshot_bank.py` | capture/restore/snapshot_sha256（对称协议最终版，见 §3） |
| `step2_snapshot/test_snapshot_equivalence.py` | Step 2 门槛单测（5 局 × 5 固定 w chunk，阈 <1e-6） |
| `step2_snapshot/collect_stuck_snapshots.py` | 快照采集（4 lane 分片，原子写，断电续跑） |
| `step2_snapshot/merge_snapshots.py` | 汇总校验（本日新增，8 项检查） |
| `step2_snapshot/debug_snapshot_diff.py` / `debug_field_diff.py` | 逐位分叉定位工具（chunk 级 / 27 字段指纹级） |
| `step2_snapshot/stuck_snapshots_lane{0..3}.pkl` | 原始 lane 产物（各 65） |
| `step2_snapshot/stuck_snapshots_merged.pkl` | **正式题库：260 快照**（按 ep_seed 排序） |
| `step2_snapshot/equivalence_test_results.json` | 单测结果（verdict=PASS） |
| `step2_snapshot/merge_validation_report.json` | 校验报告（verdict=PASS，0 error） |

## 2. 门槛单测结果（执行书 §4.3 必过项）

```
test_snapshot_equivalence.py --n_episodes 5 --seed0 760000
760002 latch@21(A_early)  err_eef=0.000e+00 err_f=0.000e+00 PASS
760006 latch@21(A_early)  err_eef=0.000e+00 err_f=0.000e+00 PASS
760007 latch@43(A_early)  err_eef=0.000e+00 err_f=0.000e+00 PASS
760009 latch@31(A_early)  err_eef=0.000e+00 err_f=0.000e+00 PASS
760016 latch@46(A_early)  err_eef=0.000e+00 err_f=0.000e+00 PASS
VERDICT: PASS (5/5 episodes)
```

恢复快照后输入相同 5 个固定噪声 chunk（r=2.0 球面），(eef_pos, f_ctl_norm) 序列与
不中断续跑参考 **逐位一致（max err = 0.0，远优于阈值 1e-6）**。

## 3. 对称协议最终版与五轮调试结论（重要技术资产）

robosuite 1.4.1 的 `env.step` 最后一个 mj_step 后不再 forward → 派生量全部滞后一子步。
capture/restore 必须严格对称。五个缺陷逐层定位：

1. **obs 未存**：恢复后重算 obs 比原轨迹新一子步（~3e-4）→ obs 存入快照原样返回。
2. **data.ctrl 未存**：env.step 每子步开头 forward 用当前 ctrl 重算 qacc 覆盖 warmstart
   → ctrl 存入快照。
3. **qacc_warmstart 语义**：必须存 forward 之前的值（=上一 mj_step 的 qacc），restore 在
   相同初值下重放 forward；存后的值使求解器初值差一步（~1e-13 混沌放大）。
4. **restore 禁 ctrl.update(force=True)**（2026-12-18）：robosuite `base_controller.update()`
   内部必做 `sim.forward()` 且 `new_update` 置位不复位；每个 env.step 实际经
   `set_goal→update` / `run_controller→update` 各 forward 一次。restore 多一次 update =
   多一轮求解器精炼（760009 err_f 9.3e-4 → 修后 0.0）。控制器缓存由重放首步的
   `set_goal→update()` 以相同初值自动刷新。
5. **qpos 存 forward 之前的值**（2026-12-18）：`mj_forward` 就地归一化自由关节四元数，
   且对已归一化四元数再归一化**非位级幂等**（1 ulp）。存后的 qpos 会被 restore 的
   forward 二次归一化（760002 qpos 差 2.2e-16 → err_f=1.26 → 修后 0.0）。

定位工具链：`debug_snapshot_diff.py`（chunk 级 a_use/qpos/site/f/obs diff）→
`debug_field_diff.py`（capture 后 vs restore 后 27 字段指纹 diff + DP 逐位自检）。
修复后 27 字段全部 bit-identical，DP 自检 0.0（策略端无非确定性贡献）。

## 4. 题库统计（260 快照）

- 采集协议：EpisodeRNGSync(env, ps, ep_seed, "v2_snap_collect_v1") → qpos[9]+=0.01 →
  DSRL(ps ckpt) + NormalAdmittance@15N 滚动 → StuckDetector 首次锁存即快照。
- seed 段 **760000–760999**（v2 批复授权训练段），4 lane 分片 (seed−760000)%4，无交叠。
- latch_tier 分布：A_early 191 / C_catchall 44 / B_timeout_contact 25。
- policy_seed 分布：ps1..5 = 40/67/65/49/39（按 lane 内序轮询）。
- 每快照含：MuJoCo 全状态（time/qpos_pre/qvel/ctrl/pre-warmstart）+ OSC goal +
  gripper current_action + admittance y_state + obs(23D) + meta（含 4×10D 接触探测
  记忆历史 hist_buffer、latch 时 wrench6d）。
- 校验（merge_snapshots.py，8 项全过）：总数 260 ≥250；ep_seed 全局唯一、范围/分片正确；
  必备字段齐全；snapshot_sha256 260/260 唯一；无 NaN/inf；日志与 pkl 计数一致。

## 5. 下一步（Step 3，未开始）

Rung-1 零训练排斥切换（`src/steer_comply/rung1_switcher.py`，执行书 §4.3 参考代码）+
Comply+SpiralMacro 基线，验证段 **79500–79599**（100 局；严禁碰 81000–81199 封箱段）出
四臂对比表；同时复核 StuckDetector z 口径参数与 unlatch_drop_z ∈ {None, 0.006}。

## 6. 纪律声明

未执行 git 操作；未改/删任何既有实验数据；M1/M2/M3 结论保持冻结；
本目录全部产物为 v2 Step 2 新增。

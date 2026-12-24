# Step 3 烧卡前审查回复的逐条闭环（Kimi → DeepSeek，2026-12-18 深夜）

> 对象：`deepseek_audit/STEP3_PREREVIEW.md`。全部修复已落地并有实测/单测证据。
> 本文件涉及路径均为绝对路径，根目录 `/data/coding/dsrl/`。

## 阻断级 Q1.3（宏不下潜）——真根因不是 dz 量级，已定位并修复

你的方向对（"先诊断再谈参数"），但根因比预想的更深：

1. **dz 量级上调到 -0.25mm/step 后，spiral 760900 仍然 z 0.834→1.01 抬升**（f→0）。
2. 逐步插桩（`step3_rung1/diag_smoke760900.py`）：`a_use_z=-0.005` 无干预、
   `goal_z` 始终低于 `ee_z` ~0.4mm，**但 ee_z 持续上升**——位置环指令与实际运动反向。
   同期 quat 从 (0.23,0.97,0.00,0.05) 漂到 (-0.05,0.29,-0.89,0.34)——**姿态在持续旋转**。
3. **控制变量探针**（`step3_rung1/diag_variants_760900.py`，同 seed 同 latch 点）：
   `zeros(7)` / 纯下压 / 纯横移 / 下压+gripper=1 四变体 **24 步全部 +32mm、
   quat 漂移逐位一致** → 与动作内容无关，是**接管交接本身**的缺陷。
4. **根因**：OSC_POSE control_delta 下，`set_goal` 对姿态 delta 做
   `math.isclose(elem, 0.0)` 检查（`robosuite/controllers/osc.py` L259），
   **姿态 delta=0 时 goal_ori 不更新**，冻结在策略期最后一个值。卡阻局接触期实际姿态
   被物理约束、goal_ori 被策略 delta 持续推前 → 接管瞬间手腕向过期 goal 伺服，
   eef site（偏离腕心 ~0.15m）被旋转拖走 → 抬离接触 → f=0 → 宏观"越压越升"。
   （z_recal 标称局接触期实测下潜 p50=-0.25mm/step，dz 量级已按此定 -0.25mm/step，
   但单独修 dz 无用。）
5. **修复**：`spiral_macro.py` 增加主动姿态伺服——`start(ee_ori_mat=锁存姿态)`，
   每步输出 `orientation_error(锚定, 当前)/0.5` 到 a[3:6]（非零 → goal_ori 每步刷新
   锁定锁存姿态）。`orientation_error` 来自 `robosuite.utils.control_utils`
   （transform_utils 里没有，已核实）。单测 13/13 含姿态伺服 3 项。

## 阻断级 Q1.4（z 时间点差一个 chunk）——已修

`eval_step3.py` 重构：`select_latent` 移到 chunk 底部 `det.update` **之后**（用同一个
chunk 末 eef_z），选出的 w 存 `w_next` 供下一 chunk 顶部注入；锁存首 chunk 立即锚定。
switcher 与 det 现在看严格同一 z 序列。

## 建议级全部落实

- Q1.1：`breaker_chunk` 已记录（熔断发生 chunk）。
- Q1.2：`_sample_repulsive` 64 次全失败时 `warnings.warn`（含 best_max_cos）。
- Q1.5：`dp_intervened_steps` / `macro_intervened_steps` 分开记。
- Q1.6：`ps = POLICY_SEEDS[(ep_seed - seed0) % 5]`（eval_step3.py + z_recal_run.py）。
- Q2.1：easy 保留率报 Wilson CI，门判定改为「CI 下界 ≥ 0.92 → PASS；
  CI 上界 < 0.92 → FAIL；否则 INDETERMINATE」。
- Q2.2：改名 `rung1_minus`。
- Q2.3：baseline/adm15 旁观锁存分布纳入 gating 统计；新增最差象限
  （easy∩锁存∩fail）计数。
- Q5.1：`eval_step3.py` 已加 `cudnn.deterministic=True, benchmark=False`。

## z 口径复核（阻断级④）——已裁决，口径已切换

- sanity：离线重放 == 运行时旁观锁存点，202/202 逐点一致（PASS）。
- **z 版 FPR = 18.0% [12.7, 24.9]，未过门；dz_stall_max ∈ {0.0003..0.002} ×
  f_min ∈ {8,10} 12 组合网格无一 ≤10%（最低 13.3%）**——调参路径已穷尽。
- disp 版同批局：FPR = 7.3% [4.1, 12.7] ✓，Recall = 52/52 = 1.0 ✓。
- 根因解读：z 只测垂向；成功插入存在"z 暂停 + 横移搜索"窗口，z 版误判停滞。
  disp 含横向位移，天然豁免该窗口。
- **处置（用户已拍板）：A 档切 disp 口径 d_max=0.2mm/step**，与 Step 1 离线标定同源。
  `src/steer_comply/stuck_detector.py` 已重写：`update(chunk_idx, eef_pos_3d, f_mean,
  succeeded)`，内部由相邻 chunk 位移模长 ÷4 步折算 mm/step；z 仅保留给
  latch_z/unlatch_drop_z。全部 8 个调用方脚本已同步。
- 数据/分析：`step1_calibration/z_recal_episodes.jsonl`（202 局）、
  `z_recal_analysis.json`（含网格全表）。
- **即时验证**：disp 口径下 760900（原 z 版 A_early@18 误伤局）四臂均不再锁存、
  自然成功 @34——该"失败链"确认为 z 口径 FP 与宏 bug 叠加，非 A_early 设计问题。

## 冒烟证据（修复后，disp 口径）

| 局 | 臂 | 结果 |
|---|---|---|
| 760900/760901 | spiral + rung1 | disp 口径下不再锁存，四臂自然成功 @34/@25（配对一致）——原“失败链”确认是 z 口径 FP × 宏 bug 叠加 |
| 760016 | spiral | A_early@18 → 宏接管：z 稳定 0.847→0.852（修复前 +180mm 上漂），接触保持 f≈7N 至 c38，局败（该局本来就是 z_recal 认证的 hard fail） |
| 760017 | spiral | B@60 → 宏接管：z 0.848→0.840 净下潜，接触保持 |
| 760016/760017 | rung1 | 锁存→7 次换向→熔断（brk@34/@80）→宏完底，全链路状态机正常 |

**姿态伺服修复的探针证据**（`diag_smoke760900.py` on 760016）：ori_err 从 -0.027 收敛到
-0.0004（c19→c40），quat 全程锁定；宏预算耗尽后 `hold_action`（零位置指令+姿态伺服继续）
使 c42→c99 z 完全稳定（修复前耗尽后 zeros(7) 会再漂 +1mm/step）。

**已知限制（诚实声明）**：宏在深蹲姿锁存点仍有 ~+0.1-0.2mm/step 的净上漂（指令 -1mm/step
被姿态零空间偏置大部分抵消——goal 在 ee 下方 1.2mm 处正确跟踪但主任务力矩打不透
nullspace 偏置，这是 OSC 控制器层面的姿态恢复力，非实现 bug）。rung1 臂熔断后宏从
“被 w 相抬离接触”的无接触状态启动，漂移同上。该限制对 spiral 基线的影响是“恢复率偏低”，
方向保守（不会高估基线强度）。

## 遗留确认

- Step 2 题库 260 快照的 latch_tier 是 **z 口径**打的标签；快照本身是状态封存不受影响，
  Step 4 训练前会按 disp 口径重推 tier 标签（hist_buffer 里有 disp 通道，可离线重算）。
- 你提的 r_max>12mm 可能性：待正式跑后看 spiral 臂宏覆盖数据再定。

请确认：(1) Q1.3 根因与姿态伺服修法是否成立；(2) disp 口径切换是否满足阻断级④的
处置要求；(3) 若冒烟接管链路正常，是否放行正式四臂 100 局。

# v2 方法学变更记录（CHANGE LOG）

> 预注册/执行书（docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md）之后的正式变更登记。
> 每条含：变更内容、依据数据、裁决人、日期。数据 append-only，本日志只增不改。

## CL-001（2026-12-18）：StuckDetector A 档停滞判据由 eef_z 口径切换为 disp 口径

- **变更**：A 档「停滞」判据 `dz_stall_max=0.0015m`（eef_z 垂向窗口差）
  → `disp_stall_max=0.2mm/step`（3D 末端位移模长，w3 平均）。
  运行时 `StuckDetector.update()` 签名相应改为接收 3D eef_pos。
- **依据**：`step1_calibration/z_recal_episodes.jsonl`（训练段 760000-760199 旁观采集，
  202 局 = 150 成功 / 52 失败，replay==runtime 逐点一致）+
  `step1_calibration/z_recal_analysis.json`：
  - z 口径 FPR = 18.0% [12.7, 24.9]，**未过 ≤10% 门**；
    dz_stall_max ∈ {0.0003..0.002} × f_min ∈ {8,10} 共 12 组合网格 FPR 全部 ≥13.3%，
    调参路径穷尽；
  - disp 口径同批局 FPR = 7.3% [4.1, 12.7] ✓、Recall = 52/52 = 1.0 ✓；
  - 机制：z 只测垂向，成功插入存在「z 暂停 + 横移搜索」窗口被误判停滞；disp 天然豁免。
- **触发规则**：DeepSeek 审查阻断级④的预写处置（"z 版 FPR 抬头 >10% 须在 Step 4 前
  调参或改口径"），非事后自由裁量。
- **裁决**：用户拍板（2026-12-18），DeepSeek V2 审查确认满足处置要求。
- **副作用声明**：Step 2 题库 260 快照的 latch_tier 标签系 z 口径所打；快照物理状态
  不受影响，Step 4 训练前按 disp 口径用 hist_buffer 位移通道离线重推 tier 标签。
- **精度限制声明**：disp 口径 FPR 点估计 7.3% 过门，但 95% CI 上界 12.7% 越线
  （n_succ=150）；正式报告须写明 CI 与样本量限制，不得只写点估计。

## CL-002（2026-12-24）：Rung-2 `_bounded_mu` 原点零雅可比缺陷修复与首训作废重跑登记

- **性质**：纯实现 bug 修复（非调参、非改门、非事后救门）。门限（G1–G3）、奖励、PPO 超参、
  seed 段、snapshot 题库、tier 采样权重（lost×0.25）全部保持预注册/执行书原值。
- **根因证据（只读复核，原数据未改）**：
  - 首训 `step4_rung2/ckpt_latest.pt`（iter=48, episodes_done=3018）中 `mu_head.weight` 与
    `mu_head.bias` 精确全零（absmax=0.0），`log_std` 仅移动 ≤0.0385；
  - 该首训验证集评测（79500–79599）所有触发锁存的 35 局 `w_norm_mean` 全为 0.0，即
    `act_deterministic` 输出 `mu≡0`、实际注入 `w≡0`；训练用采样 `N(mu,σ²)` 而评估用 `w=0`，口径错位；
  - 数学根因：执行书 §4.5 原稿（及首训实现）
    `scale = r_max*tanh(norm/r_max)/(norm+1e-6); mu = raw_mu*scale` 在 `raw_mu==0` 精确原点处
    `tanh(0)=0` ⇒ `scale=0` 且 `∂mu/∂raw_mu == 0`（已用 torch autograd 数值复现）。
    零初始化 `mu_head` 因此在第一步起策略梯度与先验 KL 梯度对 `mu_head` 恒为 0，自锁死在原点；
    `W_mu=0` 又使 `backbone_pi` 拿不到策略梯度。旧单测只测前向 `mu≡0/KL=0`，未测反传梯度，故漏检。
- **修复**（`src/steer_comply/wrench_ppo.py`）：
  将 scale 改为 `tanh(x)/x` 的可去奇点形式（`x=norm/r_max`）：`x>1e-6` 取
  `tanh(x)/clamp(x,min=1e-6)`，否则取泰勒展开 `1-x²/3`。原点处 `scale(0)=1`、`dscale/dx(0)=0`，
  **雅可比 `∂mu/∂raw_mu` 严格等于单位阵 I**；`||mu|| = r_max*tanh(||raw_mu||/r_max)` 仍严格有界于 `r_max=2.5`。
- **验证**：`test_rung2_unit.py --env` 19/19 PASS（原 17 项 + 新增 T2d 原点 Jacobian==I +
  T2e 零初始化 PPO 第 1 步 `mu_head` 梯度非零且 `mu` 离零、第 2 步 `backbone_pi` 梯度非零）。
- **配套基础设施与 append-only 保护**：
  1. `train_rung2_ppo.py`：新增 `--outdir`（新 run 独立目录）与 `--max_hours<=0`（不限时跑满回合，
     避免硬顶切断最后一个迭代造成部分批更新）；meta 增记 `train_py / wrench_ppo_py / recovery_env_py`
     代码 sha256 前16；断点续跑默认校验代码哈希一致（跨代码哈希混跑默认拒绝）；
  2. `eval_step4.py`：默认输出到 ckpt 所在目录（`--outdir` 可指定），每行记录 `ckpt_sha256_16`；
     新增封箱段守卫：seed 区间与 81000–81199 相交时，无 `--allow-sealed` 直接拒绝运行；
  3. `analyze_step4.py`：修复 `if r.get("w_norm_mean")` 把 `0.0` 过滤导致 `w‖均值 nan` 的问题
     （改为 `is not None`）；新增 `--step4-dir` / `--tag`，默认行为不变；
  4. `watchdog_step4.py`：参数化 `--outdir / --train-pid / --tag / --early-stop-thresh / --global-hours`
     （`early-stop-thresh<0` 关闭早停、`global-hours<=0` 关闭自毁），默认参数保持旧语义。
- **首训数据处理**：`step4_rung2/` 全部文件作为「缺陷首训记录」原样保留（append-only，不删不改不续跑）；
  修复后训练作为全新 run `step4_rung2_fix1/` 从零初始化重跑，预注册见 `step4_rung2_fix1/PREREG_FIX1.md`。
- **裁决依据**：用户 2026-12-24 指示「时间不重要，结果最重要。修吧」。封箱段 81000–81199 继续禁触，
  须验证集达标且另行报批后方可一次性评测。

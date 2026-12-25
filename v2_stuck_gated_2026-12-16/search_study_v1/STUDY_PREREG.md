# Stage 1 预注册：随机潜搜索分叉策略研究（纯训练段，严禁触碰 dev 与 sealed）

> 冻结时间：2026-12-24 21:26（UTC+8）。本文件落盘时 `search_study_branches.jsonl` 尚不存在，零正式研究数据。
> 预算/自主权授权：导师「自主权在我们，她只要结果，同意加预算」。

## 1. 目的与动机（诚实披露）

GateSearch v1（预注册 `../gate_search_v1/PREREG_GATE_SEARCH_V1.md`，已正式跑完验证段 100 局）结果：
- **分类器门控、easy 保留与 `oe_fti` 门大幅达标**：easy 保留 **0.986（72/73）**（Wilson CI [0.926, 0.998]，CI 下界 ≥0.92 也过门），未标记 81 局与冻结 baseline 成败差异 **0**；难题召回 **18/27 = 66.7%**、easy 误标仅 **1/73 = 1.37%**；`Δoe_fti = −8.266 [−16.372, −1.315]`（95% CI 上界 <0，G3 的 FTI 部分预演过门）；`vs rung1` Δ=+0.04 [0.00, +0.09]。
- **唯一败点在门控后的随机搜索转化率**：被标记 19 局仅 **1/19（1 个 hard）恢复**，导致总体 0.730、hard 0.037 未过 G1/G2。
- 诊断：被这 19 个标记种子中，若从第 0 步起全程随机搜索（`fresh_from0`）本可救活 **6/19（31.6%）**，而 GateSearch v1 先跑 20 步无导纳 baseline 再切随机搜索只救活 **1/19**。猜想是“每 0.2s（1 chunk）更换一次随机方向导致原地抖动，或接手后状态/随机流方差”使有效搜索转化率不足。
- 本 Stage 1 **只在训练段 `760000–760499` 的状态上做分叉实验**，寻找能提高后段随机搜索转化率的执行参数（`hold` 保持步数），完全不读取或使用 dev `79500–79599` 数据做拟合或选参。dev `79500–79599` 只用于后续 Stage 2 **一次性冻结确认**（另写 `PREREG_GATE_SEARCH_V2.md` 后再跑，且只跑一次选定配置）。

## 2. 冻结实验设计

- **K = 20 固定**；分类器超参 `reg = 0.01` 固定（与 GateSearch v1 相同的特征 `gate_features.py` sha256 `904b17d1d4596a40`）。
  - 选参阶段使用 **leave-one-policy-seed-out 5 折 OOF `p_fail`**（`K=20, reg=0.01`）；
  - Stage 1 结束时在全部 500 个训练决策人口上按同超参训练全量推理模型 `study_clf.npz`（记录 sha256，供 Stage 2 推理使用）。
- **状态子集（预注册固定）**：
  - 训练文件 `train_episodes.jsonl` 中**全部 133 个 `base_success=False` 的 hard 状态**；
  - 从其余 easy 状态中按 `np.random.default_rng(20261224).choice` 无放回抽取 **60 个 easy 状态**（对排序后的 easy 列表索引抽样）。
  - 共 **193 个状态**；分析指标 `easy_ret` 在这 60 个抽样 easy 上计算，`hard_rec` 在全部 133 个训练 hard 上计算（明确：子集是 hard 富集子集，报告中不拿子集整体成功率冒称总体成功率）。
- **每状态物理流程**：
  1. 精确重放前 K=20 个 baseline chunk（重放 `eef_z` 与历史存储值误差断言 `<1e-9`）；记录前 20 chunk 的 `pre_fti` 与 `pre_ms_peak`；
  2. 在 chunk 20 边界用 `capture_stuck_snapshot` 保存内存快照（含 `ctrl_initial_joint` 与 `observable_states`）；
  3. 对每个 `hold ∈ {1, 2, 4}` 分别 `restore_stuck_snapshot` 恢复同一物理状态，用独立 `torch.Generator`（salt=`v2_study_w_hold{hold}`，按 `(ps, ep_seed, hold)` 派生种子）产生随机序列：每当分支内 chunk 索引 `bci % hold == 0` 时重新采 `w~N(0,I_28)`，其余 chunk 复用上一次 `w`；用 `base_policy(obs,w)` + 新建并 `reset()` 的 `NormalAdmittance(f_th=15.0)` 导纳执行，最多运行 `100−20 = 80` 个搜索 chunk（总物理回合 ≤100），成功即提前终止；
  4. 整局分支指标 = pre-K 段与分支段之和/最大值（`oe_fti_total = pre_fti + oe_fti_branch`，`oe_ms_peak_total = max(pre_ms, oe_ms_peak_branch)`）。
- **分支独立性自检**：冒烟已验证同快照同分支连跑两遍结果逐位一致、pre-K 重放误差 `0.0`；分支脚本内置全量 pre-K 重放误差 `<1e-9` 断言。

## 3. 冻结分析与选参公式（`analyze_search_study.py`）

- 对每个网格点 `(hold ∈ {1,2,4}, τ ∈ {0.05,0.10,...,0.95})`：在 193 状态子集上按规则模拟（`p_fail_oof >= τ` 为标记 → 采用对应 `hold` 分支结果；未标记 → 采用 baseline 原结局与 baseline 指标）。
- 计算：`easy_ret`、`hard_rec`、`n_flag`、相对 baseline 的配对 bootstrap `Δoe_fti` 与 `Δoe_ms_peak` 95% CI（`B=10000, boot_seed=20261223`）。
- **机械选择规则**：
  1. 候选池分档：优先 `poolA = {easy_ret >= 0.94}`；若空则 `poolB = {easy_ret >= 0.93}`；若仍空走 Tier C fallback；
  2. 在选定的非空池内，若存在同时满足 `d_fti_ci上界 < 0` 且 `d_ms_ci上界 < 0` 的安全子集，则只在该安全子集里选（记录 `safety_subpool_used=True`）；否则整池选；
  3. 用字典序键 `max( (hard_rec, easy_ret, -hold, -tau) )` 选出唯一 `(hold, tau)`；
  4. **Tier C fallback**（A/B 均空时）：在全部网格上选 `max( (round(2*hard_rec+easy_ret,6), easy_ret, -hold, -tau) )`。

## 4. 后续 Stage 2 承诺与封箱纪律

- Stage 1 完成后，另写 `PREREG_GATE_SEARCH_V2.md`（冻结所选 `hold, K=20, tau`、分类器 `study_clf.npz` 哈希与代码哈希、门标准不变、dev 尚未运行的声明）后，**才运行一次验证段 `79500–79599` 100 局配对评测**；不因 dev 结果微调本公式后重测。
- 验证段若全部门预演达标，仍需用户/导师另行批准才触碰封箱段 `81000–81199`（并保持封箱只跑一次）；若未达标，如实归档并报告。
- `81000–81199` 封箱段全程 **UNTOUCHED**（评测脚本硬守卫）。

## 5. 冻结代码指纹（sha256 前16）

| 文件 | sha256 前16 |
|---|---|
| `run_search_study.py` | `5dbc2a99869ef483` |
| `analyze_search_study.py` | `835084d647bbd998` |
| `../gate_search_v1/gate_features.py` | `904b17d1d4596a40` |

冒烟记录：`--smoke` 在训练 hard 种子 `760001/760002` 上通过（`repeatable=True`、`pre_z_maxdiff=0.00e+00`、`STUDY_SMOKE_PASS`），未写正式数据文件。

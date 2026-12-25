# Stage 1b 预注册：OU 时间相关潜空间探索分叉试验（最后一轮带硬止损线的纯训练段证伪）

> 冻结时间：2026-12-25 00:35（UTC+8）。本文件落盘时已核实目录内**不存在** `fdm_branches.jsonl` 或 `fdm_run_meta.json`，零正式数据。
> 前置依据：Gemini 敌对审稿（`../search_study_v1/gemini_review_report.md`）、Kimi 核查回应与 P0/IPW 重算（`../search_study_v1/KIMI_RESPONSE.md`）。用户批准补三缺口路线、导师授权加预算；同时严格遵守预算纪律与停止线。

## 1. 目的与受约束的范围

- Stage 1（`search_study_v1/`）原冻结选参已被 IPW 与多重比较复核证伪（IPW 下选点 `d_ms` CI 跨 0、随机分支在 IPW+easy≥0.94+双力 CI 下 0/19 过线）。因此**不再以旧 Stage 1 参数进 Stage 2 / 不跑 dev**。
- Stage 1b 只测试**唯一一类明确针对机制缺陷的新后段搜索**：纯高斯逐 chunk 换 `w` 缺乏持续推力（原地抖动），而固定 `hold` 又僵硬。改用**平稳 Ornstein–Uhlenbeck（AR(1)）时间相关高斯探索 + 无进展/过载触发独立重采样**。
  - 数学性质：`w_t = ρ w_{t−1} + √(1−ρ²) ε_t`，`ε_t~N(0,I)`；只要起点为重采样的 `N(0,I)`，任何时刻的**边际分布严格为 `N(0,I)`**（不越出底座 DDIM 原生先验尺度，区别于高幅值 OOD 偏移）。单测实测边际方差 0.990≈1。
- 状态来源与 Stage 1 **完全相同**的 193 个训练段状态（`760000–760499` 中全部 133 个 `baseline` 失败 hard + Stage 1 已随机抽样的 60 个 easy，seed 列表取自 `../search_study_v1/search_study_branches.jsonl` 中 `hold=1` 行排序后的 `ep_seed`）。
- 每状态前 K=20 chunk 精确 baseline 重放（断言 `eef_z` 与历史存储最大误差 `<1e-9`）→ 同一物理快照分叉跑 3 个变体，使用各自显式独立 `torch.Generator`（salt=`v2_fdm_stage1b:{tag}`）；分支最多跑 `100−20=80` chunks（总物理回合 ≤100，成功即停），动作经 `base_policy(obs,w)` + 新建 `reset()` 的 `NormalAdmittance(f_th=15)`。
- **全程禁止读取或使用任何 dev `79500–79599` 或 sealed `81000–81199` 数据**；仿真只用本地 CPU/GPU，不调用任何外部 LLM API。

## 2. 冻结 3 个候选变体（`fdm_core.py`）

| tag | ρ（OU 相关） | k_stale（连续无进展 chunk 数阈值） | force_guard（chunk 均力触发重采样阈值 N，无则 null） | 进展阈值 progress_eps |
|---|---|---|---|---|
| `FDM_A` | 0.80 | 6 | None | 0.0002 m |
| `FDM_B` | 0.95 | 10 | None | 0.0002 m |
| `FDM_C` | 0.80 | 4 | 30.0 | 0.0002 m |

无进展判定：分支内维护历史最低 `eef_z`（初值取分支起点 `initial_z`），某 chunk 后 `last_z < z_min − progress_eps` 则视为有进展、更新 `z_min` 并清零 `stale`；否则 `stale += 1`。当 `stale >= k_stale` 或（启用 `force_guard` 且上一 chunk `f_mean > force_guard`）时，重采一次独立 `w~N(0,I)` 并清零 `stale`；否则执行 OU 更新。所有阈值公式与参数写死。

## 3. 冻结统计与唯一主检验（修正 IPW 与多重比较）

- `p_fail`：使用与 Stage 1 完全一致的 OOF 值（`K=20, reg=0.01` 的 leave-one-policy-seed-out 逻辑回归，已预存在 `search_study_branches.jsonl` 的 `p_fail_oof` 字段，逐状态原样读取）。
- **唯一主检验阈值固定为 `τ = 0.30`**（不设 τ 网格挑选；其余 `τ∈{0.2,0.25,0.4,0.5,0.6}` 仅在报告中作为描述性附表展示，明确标注非主检验、不用于通过裁决）。
- 候选数 **M = 3**（仅 3 个变体）。力指标使用 **IPW Horvitz–Thompson 加权配对 bootstrap**（193 样本中 easy 权重 = `367/60` 以代表全 367 个训练 easy，hard 权重 = 1），`B=10000, boot_seed=20261223`，并使用 **Bonferroni 校正 `α=0.05/3` 的双侧 CI（分位点 `[0.833%, 99.167%]`）**。
- 对每个变体在主阈值 `τ=0.30` 下计算：
  - `marked_hard_conv` = 被 `p_fail_oof≥0.30` 标记的 hard 中搜索成功的比例（条件转化率）；
  - `hard_rec_e2e` = 门控后总训练 hard 恢复率（未标记 hard 记 0）；
  - `easy_ret` = 60 个抽样 easy 的结局保留率；
  - `d_fti`、`d_ms_peak`（相对 baseline 配对差）的 IPW Bonferroni CI。

### 唯一主通过判据 `pass_full`（四项全部满足才为 True）
1. `marked_hard_conv >= 0.32`；
2. `easy_ret >= 0.94`；
3. `d_fti` IPW Bonferroni CI 上界 `< 0`；
4. `d_ms_peak` IPW Bonferroni CI 上界 `< 0`。

- 若有 ≥1 个变体 `pass_full=True`：仅在 `pass_full=True` 变体中按 `marked_hard_conv`（再比 `easy_ret`）选出一个作为候选，随后**另写 Stage 2 预注册**（冻结 `study` 输出参数、用全 500 训练人口重训的同 reg 分类器哈希、以及 dev 一次评测承诺），才允许在 dev `79500–79599` 跑一次确认。
- **硬止损承诺**：若 `pass_full=True` 数量为 **0**（即使存在仅缺 `d_ms` 而 FTI 过的 `pass_without_ms_gate=True` 变体，也**不**据此自动启动 dev；只记录其信息供论文机制分析）：
  - **永久停止在“在线潜空间纯/平滑随机搜索”上冲 G2 的原型试验**，不再为此消耗 GPU 预算或消耗 dev 评测次数；
  - 按已批准投稿规划转入 **B 计划主线**：将 GateSearch v1 已验证的高精度早判分流与力 FTI 降载作为安全模块贡献，把论文重心正式确立为**“点均值 steering 与盲随机搜索的双重失效机制诊断 + 逐位反事实/快照恢复评测协议”**，并把后续预算投向三缺口中**不依赖在线随机搜索**的缺口 2（跨 5 底座 seed、`+5/+15mm`、`NutAssemblyRound` 的**门控/失败预测与机制诊断泛化**，而非 G2 恢复冲线）与缺口 3（`wrist_ft_realistic` 力传感器零偏/噪声/延迟下门控与力指标鲁棒性消融），以及封箱前补齐 baseline 力字段记录的方案设计（封箱仍须 dev 有达标门候选且用户批准，否则不碰）。

## 4. 测试与冒烟记录

- 纯 CPU 单测 `test_fdm_core.py` PASS（OU 平稳边际方差 `0.990`、同种子逐位可复现、重置触发逻辑正常）。
- GPU 冒烟 `--smoke` 在训练 hard `760001/760002` 上通过：3 个变体连跑两次分支结果完全一致（`repeat_ok=True`）、pre-K `eef_z` 重放最大误差 `0.0`，`FDM_SMOKE_PASS`；冒烟未写正式数据文件。

## 5. 冻结代码指纹（sha256 前 16）

| 文件 | sha256 前16 |
|---|---|
| `fdm_core.py` | `1810be94e77097e6` |
| `run_fdm_study.py` | `1da7b937c2a06e6b` |
| `analyze_fdm_study.py` | `d9397514fd55c586` |
| `test_fdm_core.py` | `e9a6ff42f1ef0c2f` |

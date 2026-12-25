# Gap 2 偏移泛化预注册：冻结 GateSearch v1 安全分流门在 +5mm / +15mm 偏移下的跨扰动鲁棒性（B 计划）

> 冻结时间：2026-12-25 17:08:03（UTC+8，文件 mtime 精确记录）。**本文件落盘时已核实目录内不存在 `offset_gen_episodes.jsonl` 或 `offset_gen_meta.json`（零正式数据产生）**；正式 meta 于 9 秒后（17:08:12）由脚本生成，随后开始落盘正式数据。
> 路线依据：Stage 1b 已触发硬止损（`../search_study_fdm/STAGE1B_REPORT.md`），永久停止在线潜随机搜索冲 G2；长期规划文档 `docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md` **§5.4 Gap 2 路线 B**。用户于 2026-12-25 当场选择“先跑实验①偏移泛化”。
> 本实验**不检验 G1/G2 恢复率冲线门**，只检验 B 计划支柱 2“早判安全分流 + FTI 降载模块”的跨偏移零重训泛化与力安全稳健性。**绝不触碰 dev `79500–79599` 或 sealed `81000–81199`。**

## 1. 科学假设与边界
- **H-G2a（安全分流跨偏移有效）**：仅用 `+10mm` 训练段（`760000–760499`）拟合并 OOF 冻结的分类器（`K=20, τ=0.7, reg=0.01`，权重文件哈希锁定），在未见过的偏移强度 `+5mm`（更易）与 `+15mm`（更卡）上，无需重训即可保持高 easy 保留（点估计 ≥0.92）并显著降低后续接触力积分负荷。
- **H-G2b（力降载非时长混淆）**：FTI 下降在去除回合早停/时长差异后仍成立（单位时间平均力率配对差的 Bonferroni CI 上界同样 <0）。
- 明确边界：本实验的搜索后段仍是 GateSearch v1 原有的 `w~N(0,I)` 探索 + `NormalAdmittance(f_th=15)`（属于既有冻结模块的闭环执行，不是 Stage 1b 被叫停的新 OU 搜索变体研究）；hard 恢复率仅作描述指标报告，**不作为通过门，也不用于后续启动封箱**（封箱仍须另有 dev 全门正向候选与用户单独批准）。

## 2. 冻结实验条件（零 RL 重训、零分类器重训）
- **偏移操作**：严格沿用 Step3/GateSearch v1 协议，在 `EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)` 与 `env.step(np.zeros(7))` 前将 `qpos[NUT_ADR]`（`NUT_ADR=9`）增加 `offset_dx`：
  - `OFF_P5`：`offset_dx = 0.005`（+5mm），`ep_seed ∈ [761000, 761199]`（200 局）；
  - `OFF_P15`：`offset_dx = 0.015`（+15mm），`ep_seed ∈ [761400, 761599]`（200 局）。
- **seed 隔离与查重**：上述两段已全库检索确认 0 个既有 `ep_seed` 占用；每档 `policy_seed = 1 + (ep_seed - seed0) % 5` 轮转，`ps=1..5` 各恰好 **40 局**；与训练 `760000–760499`、dev `79500–79599`、sealed `81000–81199` 均无交叠。脚本内置硬守卫拒绝越界/重叠 seed。
- **冻结分类器与特征**（运行前断言 sha256 前16）：
  - `gate_clf.npz` = `01adb296e47f5134`；
  - `gate_features.py` = `904b17d1d4596a40`；
  - `train_gate_clf.py` = `35a878737f69322b`（取纯 NumPy `predict_proba`）；
  - `K=20, τ=0.7`（直接读取并断言 `gate_search_v1/clf_config.json` 的冻结值）。
- **两臂配对执行**（同一 Python 进程内、每个 `ep_seed` 先跑 `baseline` 再跑 `gate_search`，顺序固定）：
  1. `baseline`：严格 Step3 baseline（`model.predict_diffused(obs_b, deterministic=False)`，无导纳滤波），最多 100 chunk，成功即停；
  2. `gate_search`：前 K=20 chunk 与 baseline 完全相同（无滤波 `predict_diffused`），第 K 个 chunk 末未成功时计算 `p_fail`；`p_fail < 0.7` 永久走 baseline 原路（未标记），`p_fail >= 0.7` 标记后启用独立 `torch.Generator`（`W_SALT="v2_gate_search_v1_w"`）采 `w~N(0,I_28)` 经 `base_policy(obs,w)` + `NormalAdmittance(f_th=15)`（`flt.reset()` 后启用）执行搜索至成功或 100 chunk 上限。
- **跨进程/同进程确定性纪律**：`torch.backends.cudnn.deterministic=True`、`benchmark=False`、`torch.use_deterministic_algorithms(True)`，正式运行外部强制要求环境变量 `CUBLAS_WORKSPACE_CONFIG=:4096:8`（缺失则拒绝启动）。所有两臂指标**现场同采**：`oe_fti`、`oe_ms_peak`（全程峰值）、`oe_ms_postK_peak`（`ci>=K` 的 post-K 峰值）与逐 chunk `f_mean`、全精度 pre-K `z_preK_raw`。

## 3. 冻结统计与通过判据（先于数据冻结）
- 分类定义：`hard` = 同档同 `ep_seed` 的 `baseline` 失败局，`easy` = 同档 `baseline` 成功局（与 GateSearch v1 预注册定义一致）。
- 配对重采样：固定 `B=10000, boot_seed=20261223`，同档所有指标共享同一组 `idx` 重采样下标；重采样单位为 `ep_seed` 配对行。
- **多重比较校正**：两个偏移档 Bonferroni `α = 0.05/2 = 0.025`，主报告双侧 **97.5% CI（分位点 `[1.25%, 98.75%]`）**，普通 95% CI 仅作参考附列。

### 主通过门（单档 `pass_triage_safety` = 以下 3 项全过；总体 `iut_pass_triage_safety` 用交集-并集 IUT 原则要求两档都过）
1. **easy 保护门**：`easy_ret` 点估计 `>= 0.92`（沿用 GateSearch v1 预注册 H2 easy 点门，不放宽；同时报告 Bonferroni 校正 Wilson CI）；
2. **累计力降载门**：`d_fti = oe_fti(GS) - oe_fti(base)` 配对均值的 Bonferroni 97.5% CI **上界 `< 0`**；
3. **非时长混淆降载门**：`d_rate = force_rate(GS) - force_rate(base)`（`force_rate = oe_fti/(n_chunks*4*0.05)`，单位 N）配对均值的 Bonferroni 97.5% CI **上界 `< 0`**。

### 协议自检硬指标（写入摘要；若违例则结果不可信须公开披露并排查，不得改判掩盖）
- 每档 `preK_max_z_diff`（全精度 `z_preK_raw` 最大差）目标为 `0.0`；
- 未标记局 `unflagged_bitwise_equal` 违例数目标为 `0`，未标记 `max|ΔFTI|` 目标为 `0.0`。

### 次要/描述指标（不用于主门裁决，不据此追加调参或重测）
- 次要力峰值门：`secondary_pass_with_postK_ms` = 主安全门过且 `d_ms_postK`（post-K 峰值 `oe_ms_postK_peak` 差）Bonferroni CI 上界 `<0`；两档 IUT 汇总为 `iut_secondary_pass_with_postK_ms`。同时报告 `d_ms_total` 与普通 95% CI。
- 描述指标：两档 `base_succ_rate`、`gs_succ_rate`、`hard_recall_flagged`、`easy_fpr_flagged`、`hard_rec_e2e_descriptive`、`d_common_postK_fti`（公共窗口 FTI 差）以及按 5 个 `policy_seed` 分层的标记率与 FTI 差分布（按 5 簇 range/中位展示，不做单簇显著性推断）。

## 4. 结果处置承诺
- 若 `iut_pass_triage_safety=True`：支持 B 计划“安全哨兵/FTI 降载模块”对偏移强度具有零重训泛化能力；写入正式报告并纳入后续投稿主线证据。这**不改变** Stage 1b 对在线搜索冲 G2 的永久止损，也**不构成**自动触碰 dev 或 sealed 的理由。
- 若 `iut_pass_triage_safety=False`（任意一档主门不过）：如实报告哪档哪门失败，分析偏移变化下分类器分数分布漂移（`p_fail` 分布、误伤/召回变化）与搜索后段副作用；不修改分类器/τ/K 后在同段原地重测冒充成功（后续若做偏移重校准必须另立预注册并使用新未占用 seed 段）。
- 全部数据 append-only；单测与冒烟只用训练段，正式数据文件启动前不存在。

## 5. 冻结代码指纹（sha256 前 16）
| 文件 | sha256 前16 |
|---|---|
| `eval_offset_gen.py` | `f77b8f7db3aee59a` |
| `offset_gen_core.py` | `ab0ce24b43c15566` |
| `analyze_offset_gen.py` | `6f3903859274714e` |
| `test_offset_gen_unit.py` | `ff5e57adcb70e58b` |

## 6. 测试与冒烟记录（先于冻结完成）
- 纯 CPU 单测 `test_offset_gen_unit.py` **PASS**（sealed/dev/越界 seed 拒绝、跨块拒绝、每 ps 恰好 40 局平衡、配对力指标手算核对、Bonferroni z 分位 Wilson 函数）。
- `analyze_offset_gen.py --self-test` **PASS**。
- 训练段冒烟 `CUBLAS_WORKSPACE_CONFIG=:4096:8 python eval_offset_gen.py --smoke` **PASS**（输出 `OFFSET_SMOKE_PASS`；记录只写独立文件 `smoke_records.jsonl` / `smoke_meta.json`，与正式文件隔离）：
  - `seed=760900`（+5mm，真实分类器）：`base=fail`，`flagged=True`（真实标记路径完整执行并组装记录成功），`preK_diff=0.00e+00`；
  - `seed=760901`（+15mm，真实分类器）：`base=success`，`flagged=False`，`unflagged_bitwise_equal=True`，`preK_diff=0.00e+00`；
  - `seed=760902`（+15mm，强制标记）：`flagged=True` 分支记录完整，`preK_diff=0.00e+00`。

# CBF（fixed_force_penalty 力惩罚微调）vs 零重训 GateSearch vs Baseline 三系统对照预注册

> 冻结时间：2026-12-25 17:26:38（UTC+8，文件 mtime 精确由代码与外部台账记录）。**本文件落盘时已核实目录内不存在 `cbf_compare_episodes.jsonl` 或 `cbf_compare_meta.json`（零正式数据产生）**。
> 冻结后纪律：**本文件从此只读，任何勘误另立独立 AMENDMENT 文件**。脚本启动正式评测时记录 `prereg_mtime_epoch` 并在每次续跑前比对 mtime，若 PREREG 被改动将拒绝运行/续跑。
> 路线依据：B 计划三支柱与缺口 3/竞品基线边界（`docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md` §5）；用户授权“顺序我没什么意见，主要是把实验做好，做好脉络梳理和成果记载”；Gemini `gemini-4-hydrogen` 设计审查建议（`../bplan_offline_analysis/gemini_cbf_ledger_review.md`）。
> 本实验**不冲击 G1/G2 恢复线、不重启在线潜搜索研究、不触碰 dev `79500–79599` 或 sealed `81000–81199`**，只回答“训练期力惩罚 RL 微调与推理期零重训安全门控的系统边界各在哪里”。

## 1. 科学问题与资产来源
- 审稿替代方案质疑：“训练期对接触力加惩罚微调 RL 就能提成功率，为什么还需要推理期零重训门控？”
- 复用用户 11 月在本机 `NutAssemblySquare` 训练并冻结的 10 个 `ft_policy_240000_steps.zip`（共同 96 万底层步）：
  - 5 个 `baseline_seed1..5` 权重；
  - 5 个 `fixed_force_penalty_seed1..5`（项目俗称 CBF）权重。该“CBF”实为 `CBFRewardWrapper` 奖励二次惩罚微调（夹爪 3 刚体 `gripper0_eef/rightfinger/leftfinger` 的 `cfrc_ext` 平动分量绝对值累加模长超过 `f_max=400N` 时加 `-0.001*(F-400)^2`），**不是 QP 动作投影 CBF**。
  - 脚本启动时直接从 12-02 冻结 `formal_reeval_96w_2026-12-02/manifest.json` 读取这 10 个权重路径，并逐个断言当前文件完整 sha256 等于 manifest 中的 sha256（已于 2026-12-25 预核验 10/10 一致，审计文件 `../bplan_offline_analysis/cbf_baseline_ckpt_hash_audit.json`）。
- **历史数据隔离**：12-02 正式评测的力指标因 12-07 `contact.frame` struct 缺陷作废（`[QUARANTINED]`），本实验**不复用、不拼接任何 12-02 力数据**；其 native success（`0mm` 无偏移、100 chunk 不早停）仅作历史背景披露，严禁与本实验 `+10mm` 新协议结果直接相减。本实验全部物理力真值由 corrected `EnvForceExtractor`（bulk `contact.frame` + `mj_contactForce`）现场重测。

## 2. 冻结条件、seed 段与三臂执行协议
- **偏移**：`offset_dx = +0.01`（+10mm，`qpos[NUT_ADR]` 在 `NUT_ADR=9` 上加 `0.01`，与 GateSearch 分类器训练/dev 标准卡阻工况一致）。
- **seed 段**：`ep_seed ∈ [761600, 761849]`（共 **250 局**，`policy_seed = 1 + (ep_seed - 761600) % 5` → `ps=1..5` 各 **50 局**）。
  - 全库已查重：`761600–761849` 无任何既有 `ep_seed` 记录；避开实验① `761000–761199`/`761400–761599` 与 Gap 3 预留 `761200–761399`；脚本硬拒绝 dev `79500–79599`、sealed `81000–81199` 及段外任何 seed。
  - 所有三臂统一 `SALT="v2_dev_eval_v1"` 经 `EpisodeRNGSync.seed_all_for_episode` 播种（同初始环境状态与初始随机流种子；不同策略权重产生不同轨迹属预期行为）。
- **三系统臂（同一 Python 进程内、每个 `ep_seed` 严格按固定顺序串行执行）**：
  1. `System-Baseline`：`baseline_seed{ps}` 原版权重，`model.predict_diffused(obs_b, deterministic=False)` 纯策略滚动，无导纳滤波、无门控；
  2. `System-GS`：**同一 `baseline_seed{ps}` 原版权重** + 冻结 `gate_clf.npz`（sha16 `01adb296e47f5134`）+ 冻结 `gate_features.py`（sha16 `904b17d1d4596a40`），`K=20, τ=0.7`；前 K chunk 与 baseline 完全一致，第 K chunk 末未成功时 `p_fail >= 0.7` 标记后启用独立 `torch.Generator`（`W_SALT="v2_gate_search_v1_w"`）采 `w~N(0,I)` 经 `base_policy` + `NormalAdmittance(f_th=15)` 搜索；未标记则永久走 baseline 原路；
  3. `System-CBF`：`fixed_force_penalty_seed{ps}` 权重（用 `DSRL.load` 加载，已核实其训练算法为 `dsrl_na`/`DSRL`），纯策略 `predict_diffused` 滚动，无门控无导纳滤波。
  - **禁止事项**：主比较不把 `gate_clf.npz` 挂到 `System-CBF` 权重上（分类器含 `obs23` 与力特征，在 CBF 策略分布上有域偏移与 τ 失配）。
- **确定性配置**：`torch.backends.cudnn.deterministic=True`、`benchmark=False`、`torch.use_deterministic_algorithms(True)`；正式运行强制要求外部 `CUBLAS_WORKSPACE_CONFIG=:4096:8`（缺失即退出）。

## 3. 冻结指标与统计口径
- 每臂现场采集：`success`/`outcome`（100 chunk 内 `is_success` 锁存，成功即停并记录 `first_succ_chunk`）、`oe_fti`、`oe_ms_peak`、`oe_ms_postK_peak`（`ci>=20` 的 post-K 峰值）、逐 chunk `f_mean`、pre-K 全精度 `z_preK_raw`。
- 派生指标定义（脚本直接算）：
  - `succ_at_60`（记 `succ@60`）：`success and first_succ_chunk <= 60`（`first_succ_chunk` 为 0-indexed chunk 序号，明确写死）；
  - `force_rate` = `oe_fti / (n_chunks * 4 * 0.05)`（单位 N，单位时间平均接触力）；
  - `retention_on_baseline_easy_set`：在 `System-Baseline` 成功子集上各系统的成功率（`System-Baseline` 自身恒 1）。
- **配对 bootstrap**：按 `ep_seed` 行重采样，`B=10000, boot_seed=20261223`，全部指标共享同一组 `idx` 重采样矩阵（每个 `ep_seed` 的三臂数据同进退，严格配对）。差值方向统一为左减右（如 `CBF - Baseline`）。
- **多重比较校正**：主比较族取 **M=3** 个系统 vs baseline 主指标对比族（本分析对 `CBF-Baseline` 与 `GS-Baseline` 各自的主指标均报告同一 Bonferroni 阈值：`α=0.05/3=0.01667`，双侧 **98.333% CI，分位点 `[0.833%, 99.167%]`**），同时附普通 95% CI。次要比对（`CBF - GS` 头对头）报告普通 **95% CI**（分支规则次级成分见 §4 明确公式）。

## 4. 预注册双向可解释分支规则（先于数据冻结，不做事后圆谎）
本实验属**预注册系统边界比较**，不设“谁必须赢”的采纳门；由以下 4 个冻结布尔量经纯函数 `classify_branch` 做**互斥且完备**的分支归类：

- `cbf_succ_adv_base` := `d_succ_total_cbf_minus_base.bonf_ci[0] > 0`（CBF 相对 Baseline 配对成功率差 Bonf 98.333% CI **下界** > 0）
- `cbf_force_adv_base` := (`d_fti_cbf_minus_base.bonf_ci[1] < 0`) **且** (`d_rate_cbf_minus_base.bonf_ci[1] < 0`)（CBF 相对 Baseline 的 FTI 与力率差 Bonf CI **上界**均 < 0）
- `gs_force_adv_base` := (`d_fti_gs_minus_base.bonf_ci[1] < 0`) **且** (`d_rate_gs_minus_base.bonf_ci[1] < 0`)（GS 相对 Baseline 的 FTI 与力率差 Bonf CI **上界**均 < 0）
- `cbf_lower_fti_rate_than_gs` := (`d_fti_cbf_minus_gs.ci95[1] < 0`) **且** (`d_rate_cbf_minus_gs.ci95[1] < 0`)（头对头 `CBF - GS` 的 FTI 与力率普通 95% CI 上界均 < 0）

四个分支（自上而下或条件互斥，代码已单测 16 种布尔组合完备性）与固定落笔措辞：
1. `branchB_cbf_comprehensive_advantage`：条件 `cbf_succ_adv_base and cbf_force_adv_base and cbf_lower_fti_rate_than_gs`。措辞：CBF（力惩罚微调）在本协议下同时取得相对 baseline 的显著成功率提升与 FTI/力率双降载，且 FTI/力率优于 GateSearch 系统：若策略允许重训微调，训练期奖励塑形是本任务强效基线；GateSearch 定位须严格收束到权重不可重训/奖励不可改的黑盒场景。
2. `branchA_success_vs_load_complementarity`：条件 `cbf_succ_adv_base and (not cbf_force_adv_base) and gs_force_adv_base`。措辞：CBF 显著提升成功率但未显著双降载（FTI/力率未同时 CI<0），而 GateSearch 系统保持显著 FTI 与力率双降载：支撑“奖励塑形优化最终成败、推理期早判门控专注接触力负荷削减”的机制互补叙事。
3. `branchC_cbf_succ_adv_not_replicated_gs_load_stable`：条件 `(not cbf_succ_adv_base) and gs_force_adv_base`。措辞：CBF 在 +10mm 新协议下未复现相对 baseline 的显著成功率优势，而 GateSearch 保持稳定 FTI/力率降载：支持训练期力惩罚效果随卡阻偏移工况变化，零重训推理期哨兵具跨工况稳健性。
4. `mixed_or_indeterminate_report_all_ci`：以上均不满足。措辞：结果落入预注册混合/未明确分档区间：不强行套叙事，如实报告全部配对 CI、条件转移表与按 5 策略簇分布，仅陈述区间估计直接支持的结论。

## 5. 描述性附表与协议自检（不作分支门但完整报告）
- `hard` 以同种子 `System-Baseline` 失败定义；报告 `System-GS` 的 `n_flagged`、`hard_recall_flagged`、`easy_fpr_flagged`。
- **条件转移表**（检验 CBF 救回的是否为 GS 标记的同批卡阻局）：按 `(gs_flagged, System-Baseline success)` 四格分层，报告各格 `n`、GS 成功数、CBF 成功数、`mean(CBF-GS success)`。
- 按 `policy_seed`（5 簇，每簇 50 局）报告三系统 `succ_total` 分布（仅描述簇间异质性，不做单簇显著性推断）。
- 协议自检目标：`gs_unflagged_bitwise_mismatch_count == 0`、`max_preK_z_diff == 0.0`；若不达 0 必须在报告头部红色标注并追查原因，不得静默忽略。

## 6. 七个强制元字段（写入正式报告 JSON 与 MD）
`study_type`、`seed_segment`（含范围与零重叠说明）、`dev_exposure_count`（本研究新 dev 仿真为 0）、`determinism_mode`（`same_proc_cublas_locked`）、`code_and_ckpt_sha256_16`、`metric_scope`（含 `cfrc_ext` 与 `oe_*` 口径披露）、`falsification_rule`（分支判定布尔输入、分配分支与固定措辞），外加 `prereg_unmodified_since_launch` 与 `prereg_before_formal_data` 布尔核验。

## 7. 结果处置与后续关系
- 无论落入哪一分支，均作为论文“安全干预边界/竞品对照”章节证据，配合 `ledger/` 主张-证据台账登记（`status` 记为 `confirmatory` 分支边界研究结果，不冒充 G2 恢复门通过）。
- 本实验结果**不自动触发 dev 或 sealed `81000–81199` 评测**；封箱仍须严格按铁律另行报批。
- 排队纪律：在实验① `PIPELINE_EXIT_CODE` 产生且其仿真进程退出后才使用 GPU；正式评测前先在训练段跑 `--smoke`（仅写独立 `smoke_records.jsonl`，与正式文件隔离但共用 `make_row` 记录构造函数），必须输出 `CBF_SMOKE_PASS` 才允许启动正式评测。

## 8. 冻结代码指纹（sha256 前 16）
| 文件 | sha256 前16 |
|---|---|
| `eval_cbf_compare.py` | `22e27792f3495287` |
| `cbf_compare_core.py` | `4a52439a1dadbb34` |
| `analyze_cbf_compare.py` | `ff8a58be30885669` |
| `test_cbf_compare_unit.py` | `b0c1a978f06b2d99` |

## 9. 已完成测试记录
- 纯 CPU 单测 `test_cbf_compare_unit.py` **PASS**（sealed/dev/实验①与越界 seed 拒绝、每 ps 恰好 50 局平衡、`succ@60` 边界 `<=60` 与力率公式手算核对、16 种布尔组合分支函数互斥完备）。曾发现初稿漏写 `if __name__ == "__main__"` 导致空跑退出 0，已补齐并实测输出 `ALL CBF COMPARE UNIT TESTS PASS`。
- `analyze_cbf_compare.py --self-test` **PASS**（CI 字典结构与四个分支判定函数自检）。
- GPU 冒烟（在实验①释放 GPU 后由接力脚本先执行）结果写入 `smoke_gpu.log` 与本目录验收记录（不修改本 PREREG 原文，另附 `SMOKE_AND_LAUNCH_RECORD.md` 记录）。

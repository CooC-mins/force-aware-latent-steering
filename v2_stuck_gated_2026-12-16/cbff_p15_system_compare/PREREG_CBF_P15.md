# 强卡阻 +15mm 下 CBF（力惩罚微调）vs 零重训 GateSearch vs Baseline 三系统对照预注册

> 冻结时间：2026-12-25 23:25:49（UTC+8，文件 mtime 精确由代码锁定）。**本文件落盘时已核实目录内不存在 `cbf_compare_episodes.jsonl` 或 `cbf_compare_meta.json`（零正式数据产生）**。
> 冻结后纪律：**本文件从此只读，绝不编辑；脚本启动正式评测时记录 `prereg_mtime_epoch` 并在续跑时比对，变动即拒绝运行**。
> 用户授权：2026-12-25 明确指示“**以及后面的实验按好的做，经费充足**”，并已批准 Git 提交推送（`27b14ae` 已含 +10mm 全部冻结产物）。
> 本实验是已完成 `+10mm` CBF 三系统对照（`../cbff_system_compare/`，落预注册混合分支 `mixed`）的**强卡阻压力测试延伸**，机制与门控框架完全一致，只把初始偏移改为 `+15mm`（更卡）并使用全新未占 seed 段。**不触碰 dev `79500–79599` 或 sealed `81000–81199`，不重启在线潜搜索冲 G2，不把在线潜搜索当主门。**

## 1. 科学问题与动机
- 在 `+10mm` 下，训练期力惩罚微调权重（`System-CBF`）显著提升总成功率（0.668→0.760）但破坏了 16.2% 的 baseline easy，而零重训门控（`System-GS`）保住 100% easy 并显著降 FTI/力率，头对头 FTI 无显著差异而落入混合分支。
- 本实验在更强卡阻 **`+15mm`** 下回答三个预注册问题：
  1. `System-CBF` 相对 `System-Baseline` 的成功率优势与 FTI/力率降载在强卡阻下是否依然成立？
  2. `System-CBF` 对 baseline easy 的损伤模式在强卡阻下是否扩大（即训练期微调对偏移工况的脆弱性）？同时零重训 `System-GS` 是否继续以高 easy 保留换得稳定 FTI/力率降载？
  3. 两系统之间头对头（`CBF - GS`）在强卡阻下的相对位置落入预注册哪个分支（A 解耦 / B CBF 综合占优 / C CBF 成功率优势未复现且 GS 稳定降载 / 混合档）？
- 明确披露历史参照：`+10mm` 既有结果来自**另一组独立新 seed `761600–761849`**，本实验用 **`762000–762249`**，跨偏移只做描述性汇总对比，不做跨段配对 CI。

## 2. 冻结条件与三臂协议（与 `+10mm` 已验证代码同构）
- **偏移**：`offset_dx = 0.015`（`qpos[NUT_ADR]` 加 `0.015`，`NUT_ADR=9`）。
- **seed 段**：`ep_seed ∈ [762000, 762249]`（共 **250 局**，`ps = 1 + (ep_seed - 762000) % 5` → 每 `ps` 50 局）。启动前全库查重（包括文本与 `"ep_seed"` 检索）为 **0 占用**，硬拒绝 dev/sealed/其他实验段。
- **三系统同进程固定顺序串行**：`System-Baseline`（`baseline_seed{ps}` 权重纯策略）→ `System-GS`（同 `baseline` 权重 + 冻结 `gate_clf.npz` sha16 `01adb296e47f5134` / `gate_features.py` sha16 `904b17d1d4596a40`，`K=20, τ=0.7`，标记后 `w~N(0,I)` + `NormalAdmittance(f_th=15)`）→ `System-CBF`（`fixed_force_penalty_seed{ps}` 权重纯策略无门控，权重路径与完整 sha256 由 12-02 `manifest.json` 读取并启动前强制核验）。
- **禁止跨策略喂门控**：主比较不把 baseline 训练的分类器挂到 `System-CBF` 权重上（避免策略分布域偏移与 τ 失配）。
- **确定性与力真值口径**：强制 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.use_deterministic_algorithms(True)`、`cudnn.deterministic=True`；力指标全部由 corrected `EnvForceExtractor`（bulk `contact.frame`）现场测量（`oe_fti`、`oe_ms_peak`、`oe_ms_postK_peak` `ci>=20`、逐 chunk `f_mean`）。明确披露训练惩罚 `cfrc_ext`（夹爪 3 刚体 >400N）与评估真值 `oe_*`（`obj×(peg∪env)` 接触力）口径不同；12-02 旧力指标因 12-07 缺陷作废不复用。

## 3. 冻结指标、CI 与分支规则（与 `+10mm` 预注册完全一致以便跨档对照）
- 指标定义：`succ_total`（100 chunk 内成功锁存）、`succ_at_60`（`first_succ_chunk <= 60`，0-indexed）、`force_rate = oe_fti/(n_chunks*ACT*DT)`、`retention_on_baseline_easy_set`（在 `System-Baseline` easy 集合上的成功率）。配对 bootstrap `B=10000, boot_seed=20261223`，共享同一 `idx` 重采样矩阵。
- 主族 Bonferroni `M=3`（`α=0.05/3`）→ 双侧 **98.333% CI `[0.833%, 99.167%]`**，附普通 95% CI；头对头 `CBF - GS` 次级报告普通 **95% CI**。
- 四个布尔输入（完全同 `+10mm` 冻结定义）：
  - `cbf_succ_adv_base` := `d_succ_total_cbf_minus_base.bonf_ci[0] > 0`
  - `cbf_force_adv_base` := `d_fti_cbf_minus_base.bonf_ci[1] < 0` 且 `d_rate_cbf_minus_base.bonf_ci[1] < 0`
  - `gs_force_adv_base` := `d_fti_gs_minus_base.bonf_ci[1] < 0` 且 `d_rate_gs_minus_base.bonf_ci[1] < 0`
  - `cbf_lower_fti_rate_than_gs` := `d_fti_cbf_minus_gs.ci95[1] < 0` 且 `d_rate_cbf_minus_gs.ci95[1] < 0`
- 四个互斥完备分支（纯函数 `classify_branch`）与固定措辞：
  1. `branchB_cbf_comprehensive_advantage`：CBF（力惩罚微调）在本协议下同时取得相对 baseline 的显著成功率提升与 FTI/力率双降载，且 FTI/力率优于 GateSearch 系统：若策略允许重训微调，训练期奖励塑形是本任务强效基线；GateSearch 定位须严格收束到权重不可重训/奖励不可改的黑盒场景。
  2. `branchA_success_vs_load_complementarity`：CBF 显著提升成功率但未显著双降载（FTI/力率未同时 CI<0），而 GateSearch 系统保持显著 FTI 与力率双降载：支撑“奖励塑形优化最终成败、推理期早判门控专注接触力负荷削减”的机制互补叙事。
  3. `branchC_cbf_succ_adv_not_replicated_gs_load_stable`：CBF 在 +10mm 新协议下未复现相对 baseline 的显著成功率优势，而 GateSearch 保持稳定 FTI/力率降载：支持训练期力惩罚效果随卡阻偏移工况变化，零重训推理期哨兵具跨工况稳健性。
  4. `mixed_or_indeterminate_report_all_ci`：结果落入预注册混合/未明确分档区间：不强行套叙事，如实报告全部配对 CI、条件转移表与按 5 策略簇分布，仅陈述区间估计直接支持的结论。

## 4. 预注册的跨偏移描述综合（在分析脚本中固定实现）
- 报告将自动并列 `+10mm` 既有冻结 `cbf_compare_analysis.json`（记录其文件 sha256 前16 与分支）与本实验 `+15mm` 三系统的 `succ_total`、`baseline easy 保留`、`FTI 均值`、`力率均值` 变化方向，以及两档各自分支标签。
- 边界规则：**只做系统水平点估与方向的描述性综合**（两段独立 seed 不作跨段配对推断）；若 `+15mm` 下 `System-CBF` 的 easy 保留进一步下降而 `System-GS` 保持高 easy 与显著 FTI/力率降载，可在报告中表述为“跨偏移方向上训练期微调存在 easy 漂移代价、推理门控保持零重训安全保护”（标注为描述性趋势）；若趋势不成立或两档都落入混合档且点估方向不一致，如实写“未观察到一致跨偏移趋势”。

## 5. 附表、协议自检与 7 元字段
- 按 `(gs_flagged, base_success)` 四格条件转移表；按 5 个 `policy_seed`（每簇 50 局）分层成功率描述（仅报簇间分布，不做单簇显著性推断）；`hard_recall_flagged` 与 `easy_fpr_flagged`（hard 以 `System-Baseline` 失败定义）。
- 协议自检目标：未标记 `System-GS` 相对 `System-Baseline` 逐位恒等违例数 == 0，`max_preK_z_diff == 0.0`。
- 报告含七个强制元字段及 `prereg_unmodified_since_launch`、`prereg_before_formal_data` 核验；启动顺序为先训练段冒烟（`--smoke` 仅用 `760900–760902`，写独立 `smoke_records.jsonl`）过 `CBF_SMOKE_PASS` 后才启动正式 250 局；任何冒烟失败即终止不写正式数据。

## 6. 冻结代码指纹（sha256 前 16）
| 文件 | sha256 前16 |
|---|---|
| `eval_cbf_p15.py` | `ecc68f5affb5ff3e` |
| `cbf_p15_core.py` | `522005df4cc8b86e` |
| `analyze_cbf_p15.py` | `2103866270bab058` |
| `test_cbf_p15_unit.py` | `7abb8be83929a75f` |

## 7. 冻结前测试记录
- 全部 4 个脚本 `py_compile` 通过；纯 CPU 单测 `test_cbf_p15_unit.py` PASS（新增拒绝 `+10mm` 旧段 `761600/761849` 与越界 `761999/762250` 的守卫核验、每 ps 50 局平衡、`succ@60` 与力率手算、16 布尔组合分支完备性）；`analyze_cbf_p15.py --self-test` PASS。
- 预算与时间边界：用户明示经费充足；为避开凌晨 03:00 定时关机窗口，今晚只排本一档 `+15mm`（预计 1.5–2h，远早于 03:00 完成）。所有结果 append-only，登记入 `ledger/` 五件套总账。

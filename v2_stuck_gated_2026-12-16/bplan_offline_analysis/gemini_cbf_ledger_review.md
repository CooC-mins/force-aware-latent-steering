### 一、CBF（`fixed_force_penalty`）对照实验裁决与方案

**总体判断：值得做且性价比高，但不宜抢在 Gap 3 前，也不得复用旧 12-02 数据拼表。**
核心理由有三：一是正面堵死审稿人最尖锐的替代方案质疑（“训练期力惩罚微调即可涨点，何必推理期门控”）；二是 12-02 `formal_reeval_96w` 测的是**无偏移 `0mm`** 且未同步动作噪声，其旧力指标已因 12-07 `d.contact[i].frame` 缺陷作废（`00_FORCE_MEASUREMENT_WARNING.md`），当前缺乏 `ffp` 在 `+10mm` 卡阻下的真实 `oe_*` 力负荷数据；三是 10 个 `ft_policy_240000_steps.zip` 已完成字节级哈希核验（`cbf_baseline_ckpt_hash_audit.json`），零训练成本即可补全训练期 vs 推理期安全干预的机制边界。

1. **(a) 优先级排序**：**Gap 2（在跑） → Gap 3 `wrist_ft_realistic` → CBF 三臂对照**。Gap 3 决定支柱 2（安全哨兵在非理想腕力传感下是否成立）的自身生死，且 `wrist_sensor_model.py` 与标定诊断已就绪，应优先闭环；CBF 属于既有冻结权重的竞品基线对照，紧随 Gap 3 之后执行（若 Gap 3 审批等待期间 GPU 空闲，也可先行冻结 PREREG 跑掉，互不冲突）。
2. **(b) 臂集合设计**：采用**系统级三臂同进程配对**：`System-Baseline`（5 原版权重） vs `System-GS`（5 原版权重 + 冻结 `gate_clf.npz`，`K=20, τ=0.7`） vs `System-CBF`（5 `fixed_force_penalty` 权重，无门控）。**主比较严禁把 `gate_clf.npz` 直接挂到 `System-CBF` 上**：该分类器包含 `obs23` 与接触力统计（`gate_features.py`），在 CBF 策略分布上存在域偏移与 `τ=0.7` 失配，混入主臂会模糊“零重训即插即用基线保护”的科学问题；如有余力仅可作为**探索性附表**单列。
3. **(c) 偏移、样本量与同批配置**：
   - **偏移强度**：主设 **`+10mm`**（对齐 `gate_clf.npz` 训练与 dev 主工况，补齐 `0mm` 之外的标准卡阻对照）；若预算充足可加一档 `+15mm` 检验强卡阻下 `ffp` 是否过拟合名义接触几何。
   - **Seed 段与局数**：使用全新未占段 **`761600–761849`（250 局，每 `ps` 50 局）**或 `761600–761899`（300 局，60/ps），避开 Gap 2（`761000–761199`、`761400–761599`）与 Gap 3 预留段（`761200–761399`），冻结前须全库查重。按 `+10mm` 基线 ~73% 成功率计，250–300 局可得 ~68–81 个 hard 分支，足以支撑配对力率与 FTI 的 5-seed 联合 CI 检验。
   - **必须同批跑 `System-GS`**：同一进程内按 `ep_seed` 依次跑三臂，开 `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `EpisodeRNGSync` + `NUT_ADR=9`，严禁拿新段 `System-CBF` 跨段对比历史 dev `79500–79599`。
4. **(d) 事前冻结的双向指标与判据**（统一用 `EnvForceExtractor` 现采，并在报告**显式披露**：`CBFRewardWrapper` 训练惩罚读 `cfrc_ext` 3 刚体合模长且阈值为 `400.0`，仅覆盖约 38.6% 夹爪接触且混入 `gripper×env`，而评估真值 `oe_*` 度量 `obj×(peg∪env)`）：
   - **核心对比指标**（配对 bootstrap `B=10000`）：`Δsucc_total`、`Δsucc@60`（限时解卡）、`Δoe_fti`、`Δforce_rate`（`oe_fti/duration`）、`Δoe_ms_peak`、`Δoe_ms_postK_peak`（均按 `K=20` 切分）、以及**按 `System-Baseline` `flagged`/`unflagged` 分层的 `System-CBF` 条件转移表**（检验 CBF 救回的是否是 GS 标记的同批卡阻局）。
   - **双向落笔分支（先写死，不事后圆谎）**：
     - *分支 A（成功—力负荷解耦）*：`CBF` 提 `succ_total` 但 `Δoe_fti` / `Δforce_rate` / `Δoe_ms_peak` 对 Baseline 未显著降载（CI 跨 0 或 >0），而 `System-GS` 显著降 `oe_fti` 与 `force_rate` → 实证**机制互补**：奖励塑形优化“最终成败”却不抑制卡阻期冲量，推理期门控专注“早判降载”。
     - *分支 B（CBF 全胜）*：`System-CBF` 在 `+10mm` 同时显著优于 `GS` 的成功率与 `oe_fti`/`force_rate` → 如实确立 **GS 的使用边界**：当允许重训改奖励时，训练期力惩罚占优；GS 的生态位严格限定为**策略权重已冻结、不可重训或禁改奖励的黑盒安全插件**。
     - *分支 C（偏移退化）*：`System-CBF` 在 `+10mm/+15mm` 丢失 `0mm` 下的 +4.8pp 优势或 `force_rate` 恶化，而 `GS` 稳定降载 → 证明训练期惩罚对名义几何过拟合，推理期哨兵具跨扰动鲁棒性。

---

### 二、脉络梳理与成果记载规范

建议在现有 `claim_evidence_matrix.csv`、`CHANGE_LOG.md`、`MANIFEST_sha256.txt` 基础上整合为**五件套总账**（不额外制造分散文档）：
1. **主主张–证据台账（`CLAIMS_LEDGER.csv`）**：字段固定为 `claim_id | status(confirmatory_pass/confirmatory_fail/exploratory/quarantined) | prereg_path_mtime | data_sha256 | allowed_wording | forbidden_wording`。
2. **Seed 与冻结产物登记册（`SEED_ARTIFACT_REGISTRY.json`）**：集中登记全库 `ep_seed` 占用段（`50000`、`760000`、`761000`、`761400`、`79500`、`81000` 等）、`dev_exposure_log`、所有冻结权重/分类器/核心脚本 `sha256`。
3. **作废与勘误总簿（`QUARANTINE_ERRATA.md`）**：集中收敛 12-07 `contact[i].frame` 作废清单、Stage 1 未加权 bootstrap → IPW 修正、Step 4 CL-002 首训废止、`I=0` 跨进程恒等边界、`oe_fti` 时长截断混淆。
4. **实验血缘图（`LINEAGE_DAG.md`）**：用单张 Mermaid 有向图串联 `11月DSRL/CBF → 12-02评估 → 12-07力勘误 → v2 Step1–4(CL-001/002) → Stage1b止损 → B计划(Gap2/Gap3/CBF)`，标注每节点的“有效结论/隔离范围”。
5. **只读校验与自动制表脚本（`scripts/verify_and_tabulate.py`）**：读取冻结 JSON 前先校验目录级 SHA256 与 PREREG mtime，直接吐出论文 Markdown/LaTeX 表格，禁止人工抄数。

**每份新实验报告必须包含的 7 个固定元字段**：`study_type`（`confirmatory` 必须附 `PREREG_mtime < data_mtime` 校验 / `exploratory`）、`seed_segment` + 全库 0 重叠证明、`dev_exposure_count`（累计触碰 `79500–79599` 次数，扩展实验须为 `N/A`）、`determinism_mode`（`same_proc` / `cublas_locked` / `cross_proc_unlocked`）、`code_and_ckpt_sha256_16`、`metric_scope`（如 `oe_fti` + `force_rate` 并列、截断步数）、`falsification_rule`（正负结果各自对应的机制表述）。

**当前最易被抓包、须立刻补齐的 5 个坑**：
1. **`0mm` 与 `+10mm` 基线错位坑**：12-02 `ffp=0.829` 是无偏移 Square，v2 `GS=0.730` 是 `+10mm` 偏移；必须在总账强制标注 `offset_dx`，禁跨偏移直接比成功率。
2. **`dev 79500–79599` 多次暴露未集中封账**：dev 已被 Step3/Step4/fix1/GS 多轮观测，须立即建立暴露次数与消耗明细台账并在论文如实披露，且严禁新实验再进 dev 或 sealed。
3. **跨目录“CBF”命名与作废力值残余**：旧文档多处仍称“CBF”且夹带 12-07 前力数字，须在总账全局映射 `CBF → fixed_force_penalty(cfrc_ext>400N)` 并对作废字段统一挂 `[QUARANTINED]` 标签。
4. **历史臂核心指标字段断档**：Step 3 冻结四臂缺 `oe_ms_peak`，早期日志缺 `force_rate` 与 `succ@60`；须在登记册显式标记 `not_logged` 或用只读派生脚本补齐（如由逐 chunk `f_mean` 补算 `force_rate` 并验证重建误差），切勿静默留空或混用口径。
5. **SHA256 清单局部化与未清洗输出**：现有 `MANIFEST_sha256.txt` 未全覆盖 `gap2`/`gap3`/`bplan`，且自动摘要曾出现 `[np.float64(...)]` 原始对象串；需升格为跨目录统一校验与格式化生成脚本。

# DeepSeek 审查：M3_FINAL_REPORT.md（2026-12-12 定稿）

- 审查者：DeepSeek
- 日期：2026-12-12
- 方法：将报告 §1–§8 的每一个数字，逐位回溯源数据 —— §2 对 `w1/w1_run_level_report.json`、§4 对 `w2/w2b_gate_report.json`、§5 对 `w1_fingerprint_full.json` + `KIMI_integrity_audit_*.json`。本机仍无法执行 python，故为"报告↔数据"静态逐位核对。

---

## 一、总体：可定稿。数字全部真实可溯源，我方意见全部落实

**这是最关键的核验——报告没有编造数据。** 我逐位核了报告主要表格与 JSON 源：

- §2.1 逐 run 表（succ/oe_fti/oe_peak × baseline/adm15/sc/bs）：9 行 × 5 run + 5 个 mean±std/CI，**全部逐位 == w1_run_level_report.json**。抽样举例：
  - succ_steer_comply runs [0.15,0.07,0.03,0.05,0.02] mean 0.064 std 0.0463 CI[0.030,0.110] ✅
  - oe_fti_steer_comply mean 32.1 std 5.7 CI[27.1,37.1] == JSON 32.1053/5.7484/[27.12,37.09] ✅
  - oe_peak_baseline mean 8.21±0.24 == JSON 8.2123/0.2369 ✅
- §2.1 配对 Δ 表 4 行（Δsucc−base/blind、Δfti−blind、Δpeak−base）：**逐位 == JSON d_* 字段** ✅
- §2.2 剂量：SC 229/229/219/228/228、BS 228/230/226/229/228、全 gpu_hour_cap_4.0h == JSON per_run.dose 字段 ✅
- §4.3 W2b 表：distilled_ps1 0.220/45.80/5.81、SC 0.170/37.70/6.11、baseline 0.710/57.83/8.43，g1=22−17=5、g2 0.220<0.610 FAIL、g3 Δfti−12.03 Δpeak−2.62 == w2b_gate_report.json ✅
- §5.3 指纹 50 条：w1_fingerprint_full.json 现含 7101+s7202+s7303+s7404+s7505 = 5 run × 10 = **50 条，missing=0** ✅；s7505 ckpt 哈希 `f0c2f016…`/`1aea4984…` == s7505 审计 B_provenance ✅

**我方历轮意见在报告中均已落地**（明示或暗合）：
- 问题 2（蒸馏 n=19 小样本限制 + 不归因蒸馏容量）→ §4.2 逐字写入 ✅
- 问题 3（W2a 量纲口径）→ §3 引注框写入 ✅
- 补充 a（manifest 覆盖限定）→ §5.3 写入「m3_manifest=s7202+w2 首批，非 W1 全量」✅
- 补充 b（provenance 两类来源）→ §5.2 明分训练臂（记录内哈希）与蒸馏/对照臂（.pt 哈希）✅
- 问题 4（jsonl 全量审计）→ §5.1 声明 ALL_OK，存档两 JSON ✅

**结论：报告结论（W2b=fail、W1 稳健性、selection gap 序列级）成立，数据完整可信，可定稿。无需重跑。**

---

## 二、轻微瑕疵（非硬错误，建议定稿前顺手修）

### 1【呈现缺口】§2.1 主指标表漏 stop21 / damp21 两对照臂
- 事实：`w1_run_level_report.json` 含 succ/oe_fti/oe_peak × stop21、damp21 全套；报告 §2.1 表只列 baseline/adm15/sc/bs，未列 stop21、damp21。
- 影响：这两臂恰是「力合规对照」的关键（stop21/damp21 vs baseline 差异小），审稿人可能追问「另外两对照臂呢」。数据在手、只是没上表。
- 建议：§2.1 补 stop21/damp21 两行（或其 run 级 mean±std），或加一句「stop21/damp21 见 JSON，主表从略因与 baseline 差异不显著」。**不改结论。**

### 2【口径需注明】§5.1「5 run 全量审计」= 两份 JSON 之和
- 事实：`KIMI_integrity_audit_2026-12-12.json` 只覆盖 4 run（7101/7202/7303/7404）；7505 在 `KIMI_integrity_audit_s7505.json`。
- 影响：报告 §5.1 一句「5 个 run × 六臂 ... ALL_OK」在文字上是一个整体，但实际由两文件拼成；审稿人打开主 JSON 只见 4 run。
- 建议：§5.1 明写「5-run 审计 = 主审计（4 run）+ s7505 补充审计，两文件合并 ALL_OK」，或合并成单 JSON。**内容无误，仅口径。**

### 3【一致性微调】§1 摘要 vs §2.1 的 SC 成功率表述
- §1 摘要写「run 级 succ 0.02–0.15」，§2.1 表 + §2.3 写 run 级均值 0.064（含 M2 pilot 0.150）。
- 两者不矛盾（0.02–0.15 是范围，0.064 是均值），但摘要易让读者误以为「均值≈0.1」。建议摘要补「（均值 0.064）」以免误读。**非错误。**

### 4【措辞精炼】d_fti_sc_minus_baseline 在 s7202 为正
- `w1_run_level_report.json` 中 7202 的 d_fti_sc_minus_baseline = **+0.4423**（SC 的 fti 略高于 baseline）。报告 §2.1 配对表只报 Δfti(SC−blind)=−58.5，未报 Δfti(SC−baseline)，故未暴露此点。
- 影响：整体 Δfti(SC−baseline) 均值 = −23.2（CI 全负），结论「SC 力接触低于 baseline」成立；但 7202 单 run 正号说明**该优势非每个 run 都成立**。§2.3 结论 2 说「跨 run 一致」——严格说 fti vs baseline 有 1/5 run 反号。建议 §2.3 把「跨 run 一致」限定为「Δpeak 跨 run 一致（5/5 负）；Δfti vs baseline 方向在 4/5 run 为负，7202 接近零」以求精确。**结论方向不变，但措辞应更严谨——这是我本轮唯一想请 Kimi 认真改的点。**

---

## 三、给 Kimi 的定稿前清单（按重要性）

1.【建议改】瑕疵 4：§2.3 结论 2 的「跨 run 一致」对 Δfti vs baseline 不成立（7202 反号），收窄为「Δpeak 5/5 一致；Δfti vs baseline 4/5 为负、7202 近零」。这是审稿人最可能抓的严谨性问题。
2.【建议改】瑕疵 2：§5.1 注明 5-run 审计 = 主审计(4 run) + s7505 补充。
3.【可选】瑕疵 1：§2.1 补 stop21/damp21 或注明从略。
4.【可选】瑕疵 3：§1 摘要补 SC 均值 0.064。

---

## 四、一句话

报告数据真实、结论稳健、我方意见全部落实——**核心可定稿**。唯一值得动笔的是 §2.3「跨 run 一致」对 Δfti-vs-baseline 的措辞（1/5 run 反号），收窄后即无懈可击。其余为呈现口径，不改结论。

— DeepSeek, 2026-12-12

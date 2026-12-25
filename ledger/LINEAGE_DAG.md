# 实验血缘图（LINEAGE DAG）与论文三支柱映射

> 节点标签：`[有效]` 可进入对应口径证据链；`[冻结]` 不可改判；`[部分隔离]` 仅 success 等指定字段可用；`[作废]` 仅作勘误审计；`[在跑]` 预注册进行中。

```mermaid
flowchart TD
  A["11月 Square DSRL baseline×5 + CBF力惩罚微调×5 训练\n(logs/robomimic-dsrl 10个 96w ckpt，哈希已核 10/10 一致) [有效权重]"] --> B["12-02 formal_reeval_96w\n0mm 无偏移 / 50000–50199 / 100chunk不早停 [部分隔离]"]
  B --> B1["native success 0.781 vs 0.829\n(0mm 口径，禁与 +10mm 直接比) [有效-描述]"]
  B --> B2["旧力指标 / 阈值 / FTI\n受 struct contact.frame bug 污染 [作废]"]
  C["12-07 contact_frame_bug_audit 与力勘误\n隔离旧力值，确立 EnvForceExtractor bulk 路径 [有效]"] --> D["M1 Gate (corrected force)\nM1a PASS / M1b FAIL / M1c PASS [冻结]"]
  B2 -.勘误溯源.-> C
  D --> E["M2 pilot (Steer+Comply)\nD3=fail SC 0.150 vs 0.700，力门过 [冻结]"]
  E --> F["M3 Gap distill\nW1/W2a/W2b 完成，W2b=fail，selection gap 为序列级 [冻结]"]
  F --> G["v2 Step1–3：StuckDetector / Wrench6D+快照 / Rung1\nRung1 dev hard 0.037，CL-001 口径勘误 [有效负结果]"]
  G --> H["Step4 首训 Rung2 PPO\nCL-002 mu≡0 bug，dev 0.690 [作废，留档]"]
  G --> I["Step4 fix1 (CL-002 修复, 3200 回合)\nμ非零但 dev 0.690 / hard 0.037 [有效负结果]"]
  H --> I
  I --> J["GateSearch v1 (训练 OOF 冻结门 + 后段随机搜索)\ndev easy/FTI 子门过，G1/G2 未过 (转化 1/19) [有效部分达标]"]
  J --> K["Stage 1 (hold 分叉) → 未加权 bootstrap 选点作废\nIPW+P0 事后分析：w0 导纳解 11.3%，随机额外 +10.5pp [原始分支有效]"]
  K --> L["Stage 1b OU 时间相关探索三变体\n0/3 过 pass_full → 硬止损触发 [有效负结果]"]
  L -.永久关闭在线潜搜索冲 G2.-> M["B 计划三支柱 (规划文档 §5 附则)\n①双瓶颈机制 ②安全分流+FTI降载哨兵 ③协议与截断口径"]
  I --> M
  J --> M
  M --> N["离线已整合：5 底座 seed 分层 / 截断排名翻转\nFTI 时长拆解 / 跨进程加锁恒等协议 [exploratory 描述]"]
  M --> O["实验① 已完成 PASS（18:28）：Gap2 +5/+15mm 冻结门泛化\n两档 easy 1.000/0.964 且 FTI/力率 CI<0；峰值 CI 跨0 [预注册确证 PASS]"]
  M --> P["Gap3 已完成 PASS（22:32）：腕力传感器非理想消融\nR1c 与 R2 双路线 easy 与 FTI/力率全过 [预注册确证 both pass]"]
  M --> Q["CBF 三系统对照已完成（20:06）：CBF 涨成功率但伤 easy，GS 保 easy+降 FTI\n落预注册混合分支 mixed [预注册边界比较完成]"]
  S["Sealed 81000–81199\n全程 0 触碰；无 dev 全门正向候选不启动 [SEALED]"]
  O -.不构成 G1/G2 冲线.-> S
  Q -.定位生态位边界，不触发封箱.-> S
```

## 与论文三支柱的对应关系（避免散文化堆结果）
1. **机制支柱（双瓶颈）**：由 `V2_STEP4_FIX1`（点均值 μ 非零但无效）+ `SEARCH_STUDY_S1` / `STAGE1B_STOPLOSS`（在线搜索有 17–22% 恢复且降 FTI，但跨不过部署级四道门）+ `W0_P0_ABLATION`（区分导纳与随机探索贡献）支撑。明确**不说**“搜索完全失效”。
2. **安全模块支柱（早判分流 + FTI 降载）**：核心确证锚点是 `GS_V1_SUBGATE_EASY_FTI`（预注册单次的 dev easy/FTI 子门）+ `OFFLINE_FTI_DURATION`（事后时长混淆排除佐证，标注 exploratory）；泛化边界由正在跑的 `实验①`（跨 +5/+15mm）和后续 `Gap 3`（腕力传感非理想）检验。竞品/替代方案边界由计划 `CBF/ffp 三系统对照` 检验（无论结果落分支 A/B/C 均事先写死解释规则）。
3. **协议与评测口径支柱（独立成立，不受方法成败影响）**：`M1A_GATE`（原实验条件 I=0）+ 快照恢复审计 + `Q6` 跨进程恒等边界实证 + `Q7` FTI 双口径规范 + `OFFLINE_STRATA_CUTOFF` 限时解卡/迟发甩入排名翻转（由脚本从冻结 JSON 直接出表）。

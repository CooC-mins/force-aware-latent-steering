# Gemini 氢模型只读审稿：今晚三大预注册结果合起来怎么讲最强、下一步最值得补什么（经费充足）

你是 IROS 2027 方向的独立资深审稿人/方法学顾问。只读审查，严禁修改任何文件；优先只读指定小 JSON 和代码（不要尝试读 .jsonl，被 ignore 规则拦截），工具调用控制在 ~10 次以内，最终直接输出 ~1200–1800 字中文结构化建议。

## 项目背景与铁律
- 目标 IROS 2027（2027-03-01 截稿）。规划基准：`/data/coding/dsrl/docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md`（必读其 §5 修订附则）。总账：`/data/coding/dsrl/ledger/`（`CLAIMS_LEDGER.md` 可读）。
- 已硬止损永久放弃“在线潜随机搜索冲 G2”；sealed `81000–81199` 全程 0 触碰且当前无 G1/G2 全门正向候选；dev `79500–79599` 已被 9 个 100 局臂结果文件消耗，新实验全部走全新扩展新段（`761000+`）避免继续污染 dev。
- B 计划三支柱：①机制“双瓶颈”（点均值 μ 方向坍缩 + 卡阻形成后潜搜索平台）；②安全模块（GateSearch 早判分流 + FTI/力负荷降载，保护 easy）；③评测协议/口径（同进程配对+CUBLAS 锁 I=0、FTI 时长混淆双口径、限时解卡 vs 迟发甩入截断敏感性）。

## 今晚已完成的三大正式预注册结果（新扩展 seed 段、同进程 CUBLAS 锁配对、未标记逐位恒等违例均为 0、PREREG 全程未改动）
1. **实验① Gap2 偏移泛化**（冻结分类器 `gate_clf.npz` K=20,τ=0.7 零重训，新段各 n=200，`iut_pass_triage_safety=True`）：
   - JSON：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/gap2_offset_gen/offset_gen_analysis.json`
   - +5mm：baseline succ 0.775→GS 0.785，easy 保留 1.000，hard 召回 53.3%/easy FPR 2.6%，ΔFTI -7.98 [-15.31,-1.69]、力率差 -0.38 [-0.75,-0.06]N；+15mm：0.695→0.685，easy 0.964，召回 54.1%/FPR 4.3%，ΔFTI -10.60 [-21.67,-1.43]、力率差 -0.55 [-1.07,-0.11]N（M=2 档 Bonferroni 97.5% CI）。
   - 附加门 `iut_secondary_pass_with_postK_ms=False`（post-K ΔMS 峰值 CI 跨0）。总成功率基本不变。
2. **CBF（fixed_force_penalty 力惩罚奖励微调权重）三系统对照**（`+10mm`，新段 `761600–761849` n=250，预注册系统对照落入 `mixed_or_indeterminate_report_all_ci`）：
   - JSON：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_system_compare/cbf_compare_analysis.json`；正式报告 `CBF_COMPARE_REPORT.md` 同目录可读。
   - Baseline succ 0.668/FTI 61.98/力率 3.575N/时长 11.03s；GS succ 0.676/easy 保留 1.000/FTI 34.40（ΔFTI -27.57 [-47.05,-11.50] Bonf98.333%）/力率 2.20（Δ率 -1.375 CI<0）；CBF succ 0.760（CBF−Base Δsucc +0.092 [0.008,0.176] Bonf CI，头对头 CBF−GS +0.084 [0.016,0.152] 95% CI）/`succ@60` 0.736/FTI 28.51（ΔFTI -33.46 CI<0、力率也降）——但 baseline easy 保留仅 **0.8383**（改坏 26/167 easy）。
   - 头对头 CBF−GS ΔFTI 95% CI [-17.75,6.34] 跨0 → 落入预注册混合档。
   - 条件转移表：baseline 失败 83 hard 上 CBF 共救 50（60.2%），GS 门控只救 2；其中 GS 未标记 33 hard 上 CBF 救 23（69.7%），GS 标记 50 hard 上 CBF 救 27 而 GS 后段搜索只救 2；GS 未标记 165 easy 上 CBF 改坏 26。训练惩罚读 `cfrc_ext` 阈值 400N，评估真值为 `oe_*`，口径不同已披露。
3. **Gap 3 腕力传感器非理想消融**（门控特征输入端用修正腕力模型：ft_frame 局部转世界系、残余零偏 N(0,0.8²)、噪声 0.5N、50ms 延迟；导纳控制器输入统一保持 exact 力以隔离门控单变量；新段 `761200–761399` n=200）：
   - JSON：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/gap3_wrist_ft/wrist_analysis.json`
   - 总裁决 `both_R1c_and_R2_pass`：Exact-GS easy 0.9648/ΔFTI -12.95 [-25.50,-3.37]；R1c（仿射校准+冻结分类器权重，K=20 τ=0.7）easy 0.9648/ΔFTI -11.88 [-24.32,-2.49]，与 Exact-GS 的 ΔFTI 差 95% CI [-0.35,3.26] 跨0；R2（腕力特征训练 OOF 重训，选出 K=20 τ=0.8）easy 0.9789/ΔFTI -14.65 [-27.46,-4.62]，三臂力率 CI 全<0。post-K ΔMS CI 跨0。离线训练压力表：R1 裸喂把 mean p_fail 从 0.266 推到 0.347、easy FPR 从 1.6% 推到 7.1%，R1c 校准拉回 0.2624/1.36%。

## 正在 GPU 上跑的下一档（今晚 23:28 启动正式，预计 01:00–01:30 完成）
- 强卡阻 `+15mm` CBF 三系统对照（全新独立 seed `762000–762249` n=250，`offset_dx=0.015`，代码/分支规则同 +10mm 版，另预注册 +10/+15 描述综合；`PREREG_CBF_P15.md` 在 `/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_p15_system_compare/`）。注意不与实验① `+15mm` 段混用（本实验用全新独立 seed 同进程跑三臂）。

## 请你重点回答
1. **故事线整合**：这三块证据合起来（尤其 CBF 既能大救 hard 又伤 16% easy 的混合结果），怎样组织成一条**最强且不互相拆台**的论文逻辑？特别是：CBF 通过训练期 RL 微调能恢复 60% baseline hard，而推理期后段潜搜索/门控只救 ~2–4%，这是否实际上**削弱了我们原来“时序随机搜索本身能解 hard”的早期卖点、却强化了“卡阻后冻结策略的潜空间探索已平台化”的机制结论**？给出 3–4 句可直接放进 abstract/introduction 的精确表述（中文或英文均可），并明确哪些旧表述（如早期标题 *Search, Not Direction*）可能需要改名或降权！
2. **统计与审稿漏洞自查**：基于上述三个 JSON 的具体数字，哪些 CI/分母/簇异质性（`policy_seed` 5 簇）或 `succ_total` 配对 CI 下界=0.000 之类细节最容易被 IROS 审稿人攻击？（可指出 `d_succ_total_gs_minus_base` CI 下界为 0.000 不是非劣证明、easy 保留 Wilson vs 配对 CI、跨偏移描述综合不配对等）。每点给出简短修正或报告措辞建议。
3. **下一步实验优先级（经费充足，但不要无目的铺摊子）**：在 `+15mm` CBF 跑完后，接下来最值得做的 2–3 个预注册实验是什么？请在我们候选里排序并说明理由（也可提出更优替代）：
   - 候选 A：Gap3 补“导纳控制器本身也吃腕力误差”的对照（解除“门控用腕力、导纳却用精确力”的局限质疑，但需先标定腕力矢量方向给 `NormalAdmittance` 用）；
   - 候选 B：CBF 三系统在 `0mm` 偏移再补一档（把 0mm/+10mm/+15mm 三档连成曲线，检验训练期微调 easy 漂移与成功率增益随偏移的单调性；注意 +10mm 与两新段是独立 seed）；
   - 候选 C：Square 接触刚度/摩擦物理扰动泛化（零重训冻结门控 + baseline 配对，需改 robosuite geom solref/solimp 并单测）；
   - 候选 D：机制统计加固——在已有冻结轨迹上按 5 个 `policy_seed` 簇做 cluster/分层 bootstrap 敏感性重算（纯 CPU 零 GPU，看主要 FTI 结论在簇级聚类下是否仍稳健），而非再花 GPU 跑新 seed。
   - 以及是否值得重新评估“冲 dev G1/G2 正向原型并碰封箱”？请基于现有证据明确回答（我们目前的默认答案是“不碰，除非有全新非搜索机制”）。

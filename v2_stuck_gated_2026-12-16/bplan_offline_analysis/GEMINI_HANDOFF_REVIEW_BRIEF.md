# Gemini 独立二审：方向纠偏后的 Gated Latent Handoff 正向原型与最新 +15mm 证据

你是严格的 IROS/RA-L 资深审稿人兼研究战略顾问。请**只读**审查（严禁改任何文件、严禁跑 GPU 仿真——GPU 正在跑正式实验；可读下面列出的报告/PREREG/代码核对，控制在 4–8 次读文件内）。最终输出 **1500–2200 字中文**结构化意见。

## 背景：为什么找你二审
12-25 晚你一审（`gemini_synthesis_review.md`）建议把论文定位为“训练期塑形 vs 推理期哨兵的帕累托/范围型论文”，GateSearch（GS）当边界安全护盾、不当冲成功率主方法。12-26 00:10 用户明确纠偏批评：“**现在还是范围型论文，对比老师之前要求的差太多了吧**”，要求回归导师批复 §2.4 的 G1–G4 全门正向原型。现已写入 `docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md` §5.6（可只读核对）。

导师 G1–G4 原门（dev `79500–79599` / sealed `81000–81199`）：
- G1：`succ(v2) >= max(succ(baseline)+0.02, succ(adm15)+0.05)` 且 `succ(v2|easy) >= 0.92`；
- G2：`succ(v2|hard) >= 0.25`（hard = 同批 baseline 失败种子）；
- G3：相对 baseline 的 `Δoe_fti` 与 `Δoe_ms_peak` 配对 CI 上限均 `< 0`；
- G4：冻结底座 BC DP 权重 sha256 不变、无 NaN、封箱 n=200 配对齐全。
纪律不变：在线潜随机 `N(0,I)`/OU 搜索冲 G2 已硬止损（Stage 1b）；dev 须纯训练段 pilot 过 `pass_full_feas` 且用户单独批准后才写预注册碰一次；sealed 须 dev 全过后再单独批准。

## 新候选机制：Gated Latent Handoff（正在纯训练段跑可行性，勿干扰）
- 源码核查：`stable_baselines3/dsrl/dsrl.py` 的 `predict_diffused(obs)` 由各模型自己的 `policy.predict`（28D steering actor）产潜变量 `w_k`，再调 `self.diffusion_policy(obs, w_k)` 解码。加载 baseline 与 CBF（`fixed_force_penalty` 力惩罚 RL 微调）权重时均 `custom_objects={"diffusion_policy": base_policy}` 共享同一冻结底座实例（冒烟已断言 `is` 为 True）。
- 交接规则：前 K=20 chunk 走 baseline `predict_diffused`；`ci==19` 末若未成功，用冻结分类器 `gate_clf.npz`（K=20, τ=0.7 不调）判 `p_fail>=τ`。**未标记恒走 baseline 原路**；**标记局切到 CBF 微调权重的 actor 产 `w_k` 注入同一冻结底座**。两预注册变体：`H_CBF`（CBF 原生动作）与 `H_CBF_ADM`（CBF 动作+`NormalAdmittance(f_th=15)`），共享同一 `branch_seed` 扩散随机流严格配对，用 `assemble_counterfactual` 精确组装（未标记 I=0 逐位恒等）。
- 纯训练段可行性快照分支 pilot（目录 `v2_stuck_gated_2026-12-16/handoff_feas_pilot/`，**请只读核查 `PREREG_HANDOFF_FEAS.md`、`PREREG_AMENDMENT_01.md`、`handoff_core.py`、`analyze_handoff_feas.py`**）：种子 `760500–760619`（120 个，各 policy_seed 24，在分类器训练集 `760000–760499` 之外），offset_dx=+0.01，上限 MAX_CHUNKS（早停口径同 GS 系，非封箱 100 chunk 不早停）。两级预注册门（Bonf M=2 97.5% CI）：
  - `pass_succ_feas`：`hard_rec_e2e>=0.25` & `easy_ret>=0.92` & `succ_total>=base+0.02`（坦白 G1 的 `>=succ(adm15)+0.05` 项本 pilot 未跑 adm15 臂，留 dev 三臂核）；
  - `pass_full_feas`：再要求 `d_fti` 与全程 `d_ms_peak` 的 Bonf 97.5% CI 上界均 `<0`。只有 `pass_full_feas` 才给 `selected_for_dev_candidate`。
  - 注：该 pilot 凌晨因两处冒烟代码笔误失败（3 元组解包成 4 变量；`run_baseline_capture` 漏传底层 env `e` 给 `capture_stuck_snapshot`），均 0 正式数据；已按不改动原 PREREG 本体/mtime 方式写 Amendment 01 修复后于今天 14:47 重跑（`eval_handoff_feas.py` 新 sha16 `5bc8e4e8756f66cb`），冒烟 `HANDOFF_SMOKE_PASS`（整行重跑一致+共享底座）已过。目前正式在跑（早期部分种子每局约 9–40s），**尚无 pilot 汇总结果，请勿读取或统计 `feas_branches.jsonl` 半成品，只评预注册设计与后续决策规则**。

## 你一审之后才出的关键新证据：P15（+15mm 强卡阻）CBF 三系统对照
`v2_stuck_gated_2026-12-16/cbff_p15_system_compare/CBF_COMPARE_REPORT.md`（n=250 配对，+15mm，seed 762000–762249，已完结）：
- Baseline：succ 0.628、easy 保留 1.0、FTI 55.06、力率 3.284。
- GS：succ 0.636（Δ+0.008，CI 跨 0）、easy 保留 0.968、FTI 42.67（ΔFTI=-12.38，Bonf98.333% CI [-22.25,-4.11] 显著<0）、力率 Δ-0.615（CI<0）。
- CBF 全程微调：succ 0.700（Δ+0.072，Bonf CI [-0.02,0.16] 跨 0，普通95% [-0.004,0.144]）、**baseline easy 保留仅 0.7643**（比 +10mm 的 0.838 更伤 easy）、FTI 41.84（Δ-13.21，Bonf CI [-36.25,10.72] 跨 0）。
- 条件转移表（P15）：GS未标记&base失败 n=49 → CBF succ 35（0.714）；GS标记&base失败 n=44 → CBF succ 20（0.455），而 GS 在同 44 局只成 7；GS未标记&base成功 n=150 → CBF succ 117（伤 33 局）；GS标记&base成功 n=7 → CBF succ 3。GS 分类器在 P15 hard_recall_flagged=0.473，easy_fpr=0.0446。
- 预注册分支：`branchC_cbf_succ_adv_not_replicated_gs_load_stable`。

## 请回答 5 个问题（直接给判断，不泛泛而谈）
1. **机制合理性与 G4 边界**：把“CBF 微调权重里训好的 actor 产的 `w_k`”注入共享冻结底座 `diffusion_policy`，称之为“冻结扩散底座不变下的潜空间恢复/潜策略交接”是否站得住？审稿人会不会质疑“这实质是策略切换/集成（policy switching），不是潜空间引导方法创新”？如何表述（或补哪个轻量对照）才能既诚实又最贴合导师“潜空间 w 驱动恢复”立意？
2. **P15 新证据对 Handoff 前景的影响**：P15 下 CBF 全程微调伤 easy 很重（0.764）且成功率 Bonf CI 跨 0，但转移表显示在 `GS标记&base失败` 上 CBF 恢复 45.5%（20/44）远高于 GS 搜索（7/44）。Handoff 只在标记局从 K=20 接管（避开 CBF 对未标记 easy 的 33/150 伤害、继承其对标记 hard 的恢复），这个逻辑链条是否成立？有何隐藏反例（例如 Handoff 的 `hard_rec_e2e` 分母是**全部** baseline hard，而 τ=0.7 只标到约 47% hard——请粗算理论上限并判断 `hard_rec_e2e>=0.25` 在 P15 转移率下是否吃紧）？
3. **pilot 判据与统计严谨性审查**：只读 `PREREG_HANDOFF_FEAS.md` 与 `analyze_handoff_feas.py`，检查：(a) 两级门和 Bonf M=2 97.5% CI 计算是否与预注册一致；(b) 快照分支从 K=20 分叉但 baseline 参考是“全程原轨迹”（未标记者精确恒等、标记者替换后段），这种反事实组装的 `d_ms_peak`（全程峰值 max(pre_peak, branch_peak)）在 `H_CBF` 不带导纳时冲 G3 `ms_peak CI<0` 是否几乎必败？如果 `H_CBF` 容易卡 G3 而 `H_CBF_ADM` 更有希望，`full_ok` 内按 `hard_rec_e2e` 选唯一候选的排序规则是否合理？(c) Amendment 01 的 0 数据修复留痕是否合规、还有无审计瑕疵？
4. **如果 pilot 结果是 `only_succ_feas`（成功率/easy 过但 G3 力门没过）或 `none_pass`，下一步最该做什么**：请给出严格守纪律（不在同一 pilot 数据上调参确证、不碰 dev 除非全过、Stage 1b 随机搜索止损不变）的 1–2 条具体出路。例如：G3 是否本身与“换更强恢复 actor”存在结构性冲突（恢复动作往往需要更用力）？若 Handoff 成功率全门过但 G3 结构性难过，是否应建议用户/导师修订 G3 口径（如只要求 FTI 而非全程 ms_peak，或 G3 作为哨兵叠加项），还是必须在 Handoff 标记后段叠加机制降峰值？请给出你明确的倾向与代价。
5. **论文叙事兼容**：若 Handoff 最终在 dev/sealed 全门通过，论文应如何把“CBF 微调权重的跨工况局限（+15mm 伤 easy 且优势不稳）”与“把 CBF 学到的潜 actor 当作门控恢复组件嵌入冻结底座框架”统一成一个正向方法故事，而不让审稿人觉得“既然 CBF 是你 actor 的来源，你的方法只是 CBF 的门控版”？给出一句核心定位话术与主对比基线设置建议。

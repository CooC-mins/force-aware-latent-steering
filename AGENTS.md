# AGENTS.md — DSRL 接触装配项目（Kimi Code 自恢复与协作规范）

> 本文件由 Kimi Code 维护，每次会话自动加载。最后更新：2026-12-24。
> 项目状态快照见 §3；新会话先读 §3 + `数据更新记录_2026-12-24.md`（最新） + **`docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md`（已批准长期投稿路线与三缺口计划，必读）** + `docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md` 即可恢复全部上下文。

## 1. 环境与目录

- 项目根：`/data/coding/dsrl`（注意顶层是 `/data/coding`，勿写错层级）。
- Python：`/data/miniconda/envs/dsrl/bin/python`（不要用系统 python）。
- GPU：单卡 V100-32GB；训练/评估前先 `nvidia-smi` 确认空闲。
- 关键目录：
  - `m1_gate_2026-12-07/` — M1a/M1b/M1c 全套（冻结）
  - `m2_steer_comply_2026-12-09/` — M2 pilot（D3=fail，冻结）
  - `m3_gap_distill_2026-12-10/` — M3 W1/W2（已完成）、正式报告、指纹表、审计存档
  - `m3_gap_distill_2026-12-10/w1/deepseek_audit/` — 与 DeepSeek 的审查往来 + 审计脚本/结果

## 1.5 脉络梳理与成果总账（2026-12-25 建立，跨会话必读/必维护）

- 统一总账目录：`/data/coding/dsrl/ledger/`，五件套：`CLAIMS_LEDGER.csv`（及脚本生成的 `.md`）、`SEED_ARTIFACT_REGISTRY.json`（seed 占用、dev 暴露自动扫描、分类器与 10 个 baseline/CBF 权重哈希）、`QUARANTINE_ERRATA.md`（Q1–Q8 隔离与勘误，含 12-07 力 frame 缺陷、CL-002、Stage 1 bootstrap、跨进程恒等边界、FTI 时长混淆等）、`LINEAGE_DAG.md`（Mermaid 血缘图与三支柱映射）、`SHA256_MANIFEST.json` + `verify_and_tabulate.py`。
- 纪律：新增/完成实验后，在 `build_ledger.py` 登记主张（区分 `confirmatory_pass/confirmatory_fail/exploratory/quarantined`）并先改完文档，**最后**重跑 `build_ledger.py` 再跑 `verify_and_tabulate.py`（它会重核全部哈希、全库 sealed `ep_seed` 零命中、无 `np.float` 串污染，并生成 `PAPER_TABLES.md`——论文/汇报表格一律由 JSON 脚本格式化生成，严禁手抄）。
- 新实验正式报告必须带齐 7 个元字段：`study_type`、`seed_segment`（含 0 重叠）、`dev_exposure_count`、`determinism_mode`、`code_and_ckpt_sha256_16`、`metric_scope`、`falsification_rule`。

## 2. 铁律（项目纪律，逐条来自执行书/预注册）

1. **不做 git 变更**（commit/push/tag 等）除非用户当场明确批准。
2. **M1/M2 全部结论冻结**，不得事后改判（尤其 M2 pilot D3=fail）；不救门、不调参重试已冻结的判定。
3. 新实验必须**先预注册**（假设、门、seed 段、代码哈希先冻结），数据产生后不改门。
4. eval seeds 分段无交叠：80100–80599 已用（W1 五 run），80600–80699 已用（W2b）。
   **v2 批复（12-16）重新授权**：`81000–81199` 改为 v2 最终封箱测试段（G1–G4，200 局，严禁提前触碰）；
   v2 开发验证段 `79500–79599`（100 局）；卡阻快照采集训练段 `760000–760999`。
   新实验先查 `docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md` 与 `m3_gap_distill_2026-12-10/PREREGISTRATION.md` §4。
5. 数据 append-only：不改/删既有 `episodes_*.jsonl`、`ckpt_*.pt`、`train_log_*.jsonl`、manifest。
6. 数值引用须可复核（路径 + 必要时 sha256 前 16 位）；大文件哈希用 `nice -n 19` 让行训练任务。
7. 启动长任务前确认无在跑任务；恢复被中断的训练时，先按日志确认断点（先例见 2026-12-12 s7505）。
8. **【正式开跑前强制 Gemini 氢代码预审】（2026-12-26 14:55 用户立下的硬纪律）**：用户原话：“写完代码正式开跑前务必用 gemini 氢来审核，以减少时间浪费，我们之前因为这种小错误浪费了很多个三小时”。
   - **适用对象**：一切新写或修改过的闭环仿真、训练、批量评测脚本（尤其是预注册多 GPU 小时长任务），在**正式开跑前必须过此关**；单元测试 PASS 和 `--smoke` PASS **均不能豁免**（单测/冒烟可能只覆盖部分分支，且冒烟自身的构造 bug 也会挡路）。
   - **最佳时点**：优先在 **PREREG 哈希冻结前**（草稿 PREREG + 代码一起送审）完成，避免冻结后再为改 bug 写 0 数据 Amendment；若已冻结，则必须在启动正式脚本前完成。
   - **审查方式**：调用 Gemini 氢模型（默认模型 `gemini-4-hydrogen`，走 `/data/coding/tools/bin/gemini`），非交互单次只读 `--approval-mode plan --skip-trust -o text`，外层 `timeout` 硬上限（建议 600s）。把**全部相关源码文件绝对路径 + PREREG/Amendment 路径 + 冒烟日志**交给它，要求逐项静态追踪：元组/列表解包维度、变量名与函数签名/参数个数、`env` vs 底层未包装 `e` 等对象类型（如 `_observables`/`robots` 归属）、dict 键名与嵌套字段、分支覆盖路径（未标记续跑、K 前成功早停、分叉恢复、断点续跑）、文件路径存在性、PREREG mtime/代码 sha 自锁守卫是否会被误触、指标公式与预注册一致性、seed/RNG 配对逻辑。
   - **放行标准**：审查发现的 Blocker/Major 问题必须全部修复并复验（必要时二次送审或 py_compile/symtable 静态扫描）后才准启动正式；审查报告路径与结论写入预注册/数据更新记录留痕。每次调用后 `ps` 核查无残留 `gemini.js` 进程。
   - **不可用兜底**：若 17890 隧道/API 故障导致 Gemini 不可用，必须如实报告用户并获用户当场明确同意才可豁免/推迟，**严禁静默跳过**。

## 3. 项目状态快照（2026-12-12）

- **M1a PASS / M1b FAIL / M1c PASS**（冻结）。M1c Oracle Pass@16 r=2.0 = 0.730 [0.660,0.801]。
- **M2 pilot D3=fail**：成功率三门全败（SC 0.150 vs baseline 0.700），力门全过；
  n=5 稳健（0.064±0.046）。病灶：全程 steer 毁 59/70 easy 局；纯 comply 保留 95.7%。
- **机制**：W2a cos 中位 −0.045（chunk-0 无信号）+ W2b 蒸馏 0.220≈随机 0.2247
  → selection gap 为序列级现象。M3 W2b=fail（负结果）。
- **M3 W1/W2 完成**，正式报告 `m3_gap_distill_2026-12-10/M3_FINAL_REPORT.md`；W3 不进入。
  全量审计 ALL_OK；指纹 `w1/w1_fingerprint_full.json`（50 文件）。
- **待导师决策（已结）**：12-16 导师批复**选项 B**——启动正方法 v2 pilot（10–14 天，12-30 前判定），暂不走 A+。
  执行书：`docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md`（sha256 前16 a576cef4ebe15090）。
  关键修订：①M2/W1 结论对外口径改为“欠训练+噪声越界下的结果”，不宣称科学证伪；②必须引入 6D 力螺旋（τ_xyz）；
  ③决策点放 stuck 后接触期；④手写螺旋宏仅作基线 Comply+SpiralMacro，G2 门降为 ≥0.25。
- **v2 四步路线**（禁跨步启动 GPU 训练）：Step1 离线标定 StuckDetector（纯 CPU，FPR<10%/Recall>85%）→
  Step2 WrenchExtractor6D + 快照题库（逐位恢复单测 <1e-6）→ Step3 Rung-1 零训练排斥切换（验证段 79500–79599）→
  Step4 Rung-2 力螺旋记忆球面高斯 PPO（≥3000 个 25-chunk 快照回合）→ 81000–81199 一次性封箱 G1–G4。
- **v2 进展（12-18 收官）**：Step1–3 完成，DeepSeek V3 放行 Step 4；Rung-1 零训练无增益（−3pp vs adm15，
  熔断率 71%）→ 学习型 Rung-2 是必要载体。报告 `step3_rung1/STEP3_REPORT.md`；CL-001（z→disp 口径）已登记。
- **v2 进展（12-23～12-24）**：Step 4 首训于 12-24 04:09 跑至 4.5h 硬顶（3018 回合），看门狗自动完成验证段评测
  （`step4_rung2/STEP4_AUTO_SUMMARY.md`：rung2 0.690，G1/G2 点估 FAIL）。但复机审计发现**实现 bug（CL-002）**：
  `_bounded_mu` 在原点雅可比为 0，导致零初始化 `mu_head` 全程精确为 0、评估实际注入 `w≡0`，首训判为实现缺陷无效 run
  （数据 append-only 原样封存，详见 `CHANGE_LOG.md` CL-002）。已修复 `_bounded_mu`（tanh(x)/x 可去奇点，原点 Jacobian=I），
  单测 **19/19 PASS**；新增独立 `--outdir`、代码哈希续跑守卫与 **81000–81199 封箱段硬守卫**。
- **Step 4 fix1 已收官（12-24 19:25，正式负结果）**：跑满 3200 回合/50 完整迭代，`mu_head` 已训练非零但验证集
  确定性 `mu` 与采样口径均为 **0.690 / hard 0.037**（与 rung1 逐局 0 差异），G1/G2/G3 预演未过。正式报告
  `v2_stuck_gated_2026-12-16/step4_rung2_fix1/STEP4_REPORT.md`（含独立 Gemini 审计复核、σ 正则锁定与 17.5% 失败局刷满 r_prog 证据）。封箱段仍未触碰。
- **导师授权加预算（12-24 晚）**：用户转达导师「自主权在我们，她只要结果，同意加预算」。
- **GateSearch v1 已收官（20:59，`gate_search_v1/`）**：分类器门控极强（easy 0.986、CI 下界 0.926 过门、未标记局与 baseline 0 差异、
  hard 召回 18/27、easy 误标 1/73；`Δoe_fti` CI 上界 −1.32<0 过 FTI 门），但**后段随机搜索转化崩（标记 19 局仅救回 1 局）**，
  总体 0.730 / hard 0.037，G1/G2 未过。已查明随机搜索本身在 hard 上有效（`fix2_explore/fresh_from0` 探针 hard 8/27=29.6%，
  同 19 标记子集里 fresh_from0 能救 6 个而 GateSearch v1 后段只救 1 个）——瓶颈在接手后搜索执行/转化率而非分类器。
- **Stage 1 已跑完并作废不进 dev（12-24 22:45）**：`search_study_v1/` 133 hard+60 easy 共 193 状态分叉 `hold∈{1,2,4}`，57 网格无一 `hard_rec≥0.25`（最高 12%）；Gemini 审稿+Kimi 复核（`search_study_v1/gemini_review_report.md` 与 `KIMI_RESPONSE.md`）查明：①门控-恢复负相关（标记 hard 转化仅 15.5% vs 未标记 43%）；②未加权 bootstrap 因 easy 子抽样权重失真 ~6 倍，IPW 修正后选点 `d_ms` CI 跨 0 不过门，随机分支 0/19 通过双力+easy；③McNemar 不显著≠等价；④P0 `w=0+adm15` 消融证明导纳本身解 11.3% hard，随机 `w` 额外 +10.5pp（McNemar p=0.0066 显著）但不改变门控失败。
- **Stage 1b 已终局封存（12-25 15:38 完成，正式负结果，硬止损触发）**：`search_study_fdm/` 579/579 分支，`max_pre_z_diff=0.0`，未跑 dev、sealed 未触碰。固定主阈值 `τ=0.30` 下 0/3 过 `pass_full`（`passing_if_ms_not_required` 也为空）：FDM_A/B/C 标记 hard 转化仅 17.48%/11.65%/10.68%（门≥32%），Δms CI 全跨 0，但 FTI 降载 CI 全过。正式报告 `search_study_fdm/STAGE1B_REPORT.md`；`PREREG_STAGE2_FDM_TEMPLATE.md` 与 `eval_stage2_fdm.py` 永不触发、严禁运行。
- **已转入 B 计划（12-25，经 Gemini 独立审查收窄口径）**：长期规划文档追加 **`docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md` §5 修订附则（必读，与原 §1–2 冲突处以 §5 为准）**：① 弃用夸大版“双重失效”，改用**双瓶颈**（点均值 μ 方向坍缩 + 卡阻形成后在线潜搜索平台期：搜索能救 17–22% 且降 FTI，但跨不过部署级全门）；② 支柱 2 改为 GateSearch 早判安全分流 + FTI 降载模块的边界与鲁棒性；③ 支柱 3 更正“GS v1 未标记 81 局 0 差异”为**仅成败标签 0 差异、跨进程未加锁非逐位恒等**（77/81 轨迹分叉，分歧始于 chunk 7–15），并补 `oe_fti` 时长混淆双口径（公共窗口 FTI 与力率证明 GS v1 降载非时长假象）与截断排名翻转证据（adm15 的 2/27 hard 全在 chunk>60，截断≤60 后 GS_v1 1/27 > adm15 0/27）。
- **已拍板长期投稿路线（12-24 21:56 用户批准，必须按此推进）**：
  - **放弃**“再做一个潜空间 RL/门控 wrapper 拼涨点”的主卖点（正面撞 DSRL、SDN、FIRe 和力触 VLA 浪潮，且我们尚无全门正结果）；
  - **确立论文三支柱**：①机制命题“接触卡阻要的是门控下的时序随机搜索，不是可学的点均值方向 `μ(s)`”；②证明机制能指导构造出的**全门达标正向原型**；③独立成立的**逐位反事实评测与快照恢复协议**（RNG 同步 I=0 恒等 + MuJoCo frame 访问器审计 + “限时主动解卡 vs 超时自然甩入”指标口径分离）。
  - **已批准补三个缺口（详见 `docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md`）**：
    1. **缺口 1**：拿到 dev 预演全门达标原型 → 用户单独批准后一次性跑封箱 `81000–81199`（封箱脚本须全臂现采 `oe_fti` 与 `oe_ms_peak`，并核底座 ckpt sha256 做 G4）；
    2. **缺口 2 泛化矩阵**：跨 5 个底座策略 seed 分层、`+5mm/+15mm` 扰动、第 2 个同构 robosuite 任务 `NutAssemblyRound`（**禁跨 ManiSkill3**；新 seed 段先全库查重再在各自预注册冻结）；
    3. **缺口 3 传感与竞品边界**：补 `wrist_ft_realistic` 腕力传感器**去皮零偏+噪声+延迟**消融，以及与 DSRL / SDN / FIRe / 力触 VLA / GPT-Ada 的机制定位对照。
  - **目标会议与节点**：**IROS 2027（官方截稿 2027-03-01，已核实 IEEE RAS；ICRA 2027 已于 2026-09 截稿勿再排）**。12/29–30 向导师交阶段报告并对齐此计划；12 月底拿封箱原型、1 月完成泛化与传感消融、2 月中完稿、2 月底前投出。备选 RSS 2027 / CoRL 2027 / RAS·Autonomous Robots 期刊（见规划文档）。
- **Git / SSH**：远端为**公开仓库** `git@github.com:CooC-mins/force-aware-latent-steering.git`（分支 `steering-mvp`）。
  可用私钥是持久盘上的 `/data/.ssh/id_ed25519`（GitHub 上 Dec 5 添加的 `1503994886@qq.com` key，12-24 实测认证通过；
  原 `/root/.ssh` 在容器层重启会丢，现 `/root/.ssh` 软链到 `/data/.ssh` 并配了 `config` IdentitiesOnly）。
  12-13 曾加过一把新 key（`SHA256:/gbIkhUIj...`）但私钥已随旧 `/root/.ssh` 丢失且从未使用，可留可删。
  `.gitignore` 已排除 `.pt/.jsonl/.pkl/.npz/.tar.gz` 等大文件，入库的是代码/报告/meta/manifest 哈希；公开库提交前须扫密钥。

## 4.0 【终路线锁定（2026-12-27 14:20 用户批准并锁死，最高优先级，禁止再换路线）】
> **单实验串行铁律（用户 23:25 补充）**：一次只跑 1 个预注册实验；跑完出报告即停，**禁止自动接力下一个新实验/新轮次/新阶段**；下一个实验必须经用户单独确认后单独启动（不排在半夜无人盲跑）。每个新实验开跑前必须 GPU 冒烟 PASS。B1 当前在跑的单个实验内部 train→eval 已有冒烟 PASS 与训练完成哈希门保护，且跑完即停。
> **【23:19 实时状态】B1 第 1 轮正式流水线已于 23:19:52 冻结 `PREREG_CBF_V2_B1.md`（sha16 `3c58eb8eae9dfd5a`、权限 444、mtime epoch `1798384792.3566206`）并在独立 `nohup` 下启动（runner `run.pid`，目录 `v2_stuck_gated_2026-12-16/cbf_v2_controlled/`），当前 `STAGE=TRAIN_FORMAL`。预检选定惩罚 Config A（`b1_penalty_frozen.json`），双 GPU 冒烟均已 PASS，冻结前最后一次改动已过 Gemini 氢 `PASS_TO_FREEZE`。严禁编辑 PREREG、b1_meta、6 个冻结代码与 `run_b1_formal.sh`。查进度看 `STAGE.txt`（TRAIN_FORMAL→EVAL_FORMAL→ANALYZE→DONE）、`train_formal.log`、`pipeline.log`；`b1_train_done.json` 出现后训练完成进入评测（评测支持断点续跑）。
用户原话：“批准，同时把这个路线记好，这就算是我们的终路线了吧，我不想再变动了”。
**锁定路线 `Controlled-OE-DSRL` 的执行骨架（后续所有新 PREREG 只能沿此骨架向下推进，不得另开分支赛道）**：
1. **专家命名纪律（Q11/Q12 勘误）**：旧 `fixed_force_penalty` 权重（代码变量 `models_cbf`）训练时 400N `cfrc_ext` 惩罚 67/80 窗口严格 0、13/80 窗口偶发 `-6~-327` 极端离群尖峰，**严禁**称“力正则/力安全专家”；统一称 `CBF_old` / `Indep-DSRL`（另一独立 RL 盆地权重）。PG/SG 预注册裁决与实测行为数据继续有效。
2. **B1（1-seed `ps=1` 快筛，预算上限 ~18h 两轮硬顶）**：从 `CKPTS_BASE[1]`（baseline 240k）经 `DSRL.load` 暖启动（actor+critic 权重完整恢复），`OEForcePenaltyWrapper` 置于 `ActionChunkWrapper` **内层**逐 env-step 读取 `EnvForceExtractor` 的 `oe_sum_pegenv` 施加**有界 Huber 超额惩罚**（单步惩罚严格封顶，不炸 Q），训练器用原生 `_setup_learn`/`_store_transition`、预填用 `model._sample_action(learning_starts=0)` 不用均匀随机、先 critic-only burn-in 再联合微调、重置 Adam 动量与温和 LR。惩罚参数在 PREREG 冻结前由专用训练种子 baseline 力预检确定性选出并冻结。正式 4 臂：`baseline` / `CBF_v2_t0` / `Route_v2`（复用 SG 冻结 `PhaseStallGate` 常量切到新专家）/ `CBF_old_t0`（盆地对照）；固定顺序层级检验（FWER α=0.05，免 Bonf）：**先测 `CBF_v2_t0`（Δsucc 95%CI lo>0 且 easy_ret≥0.94），仅当其不过时测 `Route_v2`（Δsucc lo>0 且 easy_ret≥0.94 且对 `CBF_v2_t0` 的 easy 优势）**，选出唯一胜者（或 `none_pass`）。正式评测段 `763600–763799`（n=200，全固定 `ps=1`）。最多 2 轮；第 2 轮仅当第 1 轮 `none_pass` 且只按预注册规则调惩罚强度时使用**全新预留段 `764800–764999`**，绝不复用第 1 轮已看过的评测段。2 轮均 `none_pass` 触发硬止损：不扩 5-seed、不自行换新赛道，如实向用户报账停待指示。
3. **B2/B3（仅 B1 出唯一胜者后执行）**：按冻结惩罚奖励补齐 `ps=2..5` 暖启动训练 → 全新独立确证段 `763800–764199` 内选定冻结 n（ps 各 n/5）验证 B1 选出的**唯一胜者 M=1**（95% CI 主门，含 `baseline` 与对应单策略/参照臂公平对照，门值在 B3 PREREG 冻结）。B3 主门 FAIL 熔断，不进 B4/B5。
4. **B4（非对称跨偏移矩阵）**：预留 `764200–764399`（0mm 非劣门）、`764400–764599`（+5mm）、`764600–764799`（+15mm）各 n=200 全新段；0mm 主门为对 baseline 非劣（95%CI 下界 > -0.03 且 easy 保护），偏移块按 B4 PREREG 冻结的 fixed-sequence/Holm 门。
5. **B5（sealed 一次性盲测）**：最终方法/权重/代码 100% 冻结 + B3/B4 达标 + 用户当场单独批准后才启封 `81000–81199`（n=200）。永不触碰 dev `79500–79599`。
6. 每阶段代码正式开跑前必须过 **Gemini 氢冻结前代码预审 `PASS_TO_FREEZE`**（单测/冒烟 PASS 不豁免），所有新 PREREG 先 `chmod 444` 冻结再产正式数据。SG（`763400–763599`）正在按原冻结 PREREG 跑完，只作旧盆地权重参照，不干涉、不扩跑 A 线。

## 4. 复机后待办（B 计划阶段，更新于 2026-12-25 晚）

> **【2026-12-27 最新记忆入口】**：跨重启完整交接与当前战略定调请优先读 `HANDOFF_NEXT_SESSION_2026-12-27.md`（含 12-27 用户“不问导师细节、自主追顶刊 SOTA、允许调氢/Neon、连着跑”的最新指示与在跑 PG 实验续跑指南）。

0. **已完成且预注册主门 PASS（18:28 收官）**：Gap 2 偏移泛化实验① `v2_stuck_gated_2026-12-16/gap2_offset_gen/`（预注册 `PREREG_OFFSET_GEN.md` 先于数据冻结，+5mm/+15mm 各 200 局，冻结 GateSearch 分类器，同进程配对+CUBLAS 锁，非 G2 冲线门）。PID 见 `pipeline.pid`，日志 `pipeline.log`，完成自动跑 `analyze_offset_gen.py` 写 `PIPELINE_EXIT_CODE`，支持断点续跑。正式报告 `gap2_offset_gen/OFFSET_GEN_REPORT.md`（`iut_pass_triage_safety=True`，但 `iut_secondary_pass_with_postK_ms=False`，口径只说降 FTI/力负荷与保护 easy，不说降峰值或涨成功率；未标记逐位恒等违例 0）。
0b. **CBF 三系统对照已完成（20:06，预注册混合分支 `mixed_or_indeterminate_report_all_ci`）**（目录 `cbff_system_compare/`）：首跑 18:33:33 因正式 done 读取缺 `os.path.exists` 守卫在 0 行正式数据时 FileNotFoundError 崩（已按 0 数据事故写 `PREREG_AMENDMENT_01.md`、旧 meta/退出码改名留存，新脚本 sha16 `a0575700dd0e9652`）；18:42 复跑冒烟通过（`CBF_SMOKE_PASS`）后重启正式，外层 PID 见 `restart.pid`，日志 `pipeline.log`，首行已落盘且 `unflag_eq=True, preK_diff=0.0`。**严禁编辑 `PREREG_CBF_COMPARE.md` 与运行中脚本（脚本带 PREREG mtime 与代码哈希拒跑守卫）**。正式报告已生成 `cbff_system_compare/CBF_COMPARE_REPORT.md`（CBF 涨成功率 0.760 vs base 0.668 但 baseline easy 保留仅 0.838；GS 保 easy 1.0 且显著降 FTI/力率；头对头 FTI CI 跨 0 落混合分支，已入 `ledger/`）。
0c. **Gap 3 腕力传感闭环已完成（22:32，预注册总裁决 `both_R1c_and_R2_pass`）**：正式报告 `gap3_wrist_ft/WRIST_ABLATION_REPORT.md` 与 `wrist_analysis.json`（R1c easy 0.9648、R2 easy 0.9789，ΔFTI 与力率 Bonf97.5 CI 均<0，相对 Exact-GS 的 ΔFTI 95%CI 跨0 衰减很小，未标记 I=0 违例 0；导纳输入保持 exact 的单变量范围须披露，post-K 峰值 CI 跨0）。PREREG 全程未改动。今晚三大实验（Exp①偏移、CBF 对照、Gap3 腕力）均已收官，GPU 空闲，无后台实验进程。
0d. **当前在跑（23:28 进入正式，预计 ~01:00–01:30 完成）**：强卡阻 `+15mm` CBF 三系统对照 `v2_stuck_gated_2026-12-16/cbff_p15_system_compare/`（`PREREG_CBF_P15.md` 23:25:49 冻结，sha16 记录在文件；`Amendment 01` 修复拷贝脚本内部旧 `.py` 哈希文件名引用、0 正式数据；`eval_cbf_p15.py` 新 sha16 `9d5f59f9ccbaccb2`）。全新 seed `762000–762249` n=250（50/ps，`offset_dx=0.015`），三系统与分支规则同 `+10mm` 版一致，外加预注册的 `+10/+15mm` 描述综合表。**严禁编辑 PREREG 与运行脚本**（mtime/哈希锁）。PID 见 `run.pid`，日志 `pipeline.log` 与 `STAGE.txt`，完成自动写 `CBF_COMPARE_REPORT.md` 和原子 `PIPELINE_EXIT_CODE`（避开 03:00 关机窗口，只排了这一档）。
0e. **AdmitGate 消融已冻结 PREREG 但顺延未跑（0 数据）**：`admitgate_ablation/PREREG_ADMITGATE.md` 与代码哈希原样冻结未动；原睡眠等待壳已于 00:15 安全停止（详见 `DEFERRED_NOTE.md`），优先算力让给 G1–G4 正向可行性试验。后续要跑可直接执行 `run_admitgate_now.sh`。
0f. **Handoff 纯训练段可行性已完成（2026-12-26 15:40，`none_pass`、selected=None、未进 dev；GPU 现空闲）**：P15 结果见 `cbff_p15_system_compare/CBF_COMPARE_REPORT.md`（分支 `branchC_cbf_succ_adv_not_replicated_gs_load_stable`）。Handoff 首跑冒烟因两处笔误失败（均 0 正式数据），已写 `handoff_feas_pilot/PREREG_AMENDMENT_01.md` 修复（`eval_handoff_feas.py` 新 sha16 `5bc8e4e8756f66cb`，原 PREREG 本体 mtime/哈希未动），冒烟 `HANDOFF_SMOKE_PASS`（repeatable=True，共享底座=True）后进入正式。原排队记录：用户明确批评“现在还是范围型论文，离老师要求差太多”，长期规划已追加 **`docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md` §5.6 纠偏附则（必读）**。当前在跑 P15 `+15mm` CBF 对照（目录 `cbff_p15_system_compare/`，跑完自动写 `PIPELINE_EXIT_CODE`）；随后自动接力 **Gated Latent Handoff 纯训练段可行性分支预注册**（目录 `v2_stuck_gated_2026-12-16/handoff_feas_pilot/`，`PREREG_HANDOFF_FEAS.md` 00:14:53 冻结 sha16 `d8acdb902a96833c`，**严禁编辑 PREREG 与 4 个脚本**）：未标记恒走 baseline、标记切到 CBF 训练好的潜 actor `predict_diffused` 注入同一个冻结 `base_policy`（G4 底座不变，非随机搜索），测 `H_CBF` 与 `H_CBF_ADM` 两变体在 `760500–760619`（120 训练种子）的反事实门控效果，两级预注册门 `pass_succ_feas` / `pass_full_feas`。链 `run_handoff_feas_after_p15.sh`（PID 见 `chain.pid`）纯文件等 P15 退出，≤01:20 自动跑，否则顺延写 `DEFERRED_SAFE_WINDOW` 并建 `CHAIN_DONE`（届时安全时段直接 `bash run_handoff_feas_now.sh`）。**纪律：只有 `pass_full_feas` 通过且用户单独批准后才写 dev 预注册跑 dev；dev 全 G1–G4 过且用户再批准才碰 sealed！**
0g. **Recoverability-Gate Handoff 纯训练段可行性已收官（17:45，`none_pass`、selected=None、未进 dev；GPU 空闲）**：目录 `v2_stuck_gated_2026-12-16/handoff_recgate_pilot/`，PREREG `PREREG_RECGATE_FEAS.md`（2026-12-26 16:19:25 冻结，chmod 444，sha16 `54977ef3ef16e6ca`）+ 冻结前 Gemini 氢两轮代码预审（终审 `PASS_TO_FREEZE`，修复了漏加载 `clf` 的 Blocker）。全新纯训练种子 `760702–760851`（n=150，ps 各 30，与快照库/旧 pilot 零重叠）；门规则 `p_fail<=t`（`t_cbf=0.50`/`t_adm=0.60` 冻结于 `gate_thresholds.json` sha16 `9223b8c10a846550`）。严禁编辑 PREREG 与在跑脚本（哈希+mtime 硬锁）；严禁触碰 dev/sealed；只有 `pass_full_feas` 才给候选资格且仍须用户批准另写 dev PREREG。**新纪律（§2 第 8 条）：今后任何新/改代码正式开跑前必须先过 Gemini 氢代码预审。**
0h. **Progress-Timeout Handoff 已收官（2026-12-26 23:29，`g12_full_pass_g3_fail`、`selected_for_dev_candidate=None`、未进 dev；GPU 空闲）**：目录 `v2_stuck_gated_2026-12-16/progress_timeout_pilot/`，正式报告 `PT_HANDOFF_REPORT.md` 与 `pt_analysis.json`（7 强制元字段齐全）。200/200 完成，`PIPELINE_EXIT=0`，PREREG（sha16 `756413eb2cdec6ca`）mtime 与全部冻结代码 sha16 全程未变，零 dev/sealed。base succ 0.755（easy 151/hard 49）、adm15 succ 0.735（G1 线 0.785）。`V1` succ 0.805（+0.050，95%CI [0.005,0.10]）/hard_rec 0.3469/easy_ret 0.9536；`V4` succ 0.810（+0.055，95%CI [0.005,0.105]）/hard_rec 0.3673/easy_ret 0.9536——**两候选均过完整 G1（含 adm15+0.05 与 easy≥0.92 点门）与 G2**，但 G3 双力 Bonf97.5% CI 上界全 >0（V1 ΔFTI=-2.99 [-19.79,15.26]、ΔMS=+0.18 [-0.88,1.22]；V4 ΔFTI=+1.48 [-17.56,22.76]、ΔMS=+0.04 [-1.04,1.10]），`pass_full_feas` 均 False。关键机制事实：K=20 切换判定在 chunk `ci=20` 步进前执行，此刻 baseline/adm15 在 200 局中 **0 局已成功**，故 V1/V4 `switched_at_K`=200/200（100% 切换，正式段无未切换子样本；两变体实质等价于“前 20 chunk baseline/adm15 预热 + 后 80 chunk 无条件 CBF actor”），说明成功率与 hard 恢复提升来自后段 CBF actor 本身而非分类/超时筛选隔离。按预注册纪律未授权 dev，向导师汇报 G1/G2 正向信号并申请裁决 G3 口径与是否另批 dev。
0i. **已收官（2026-12-27 05:20，`easy_protection_only_no_sig_succ_gain`、`pareto_ok=[]`、`recommended=None`、未进 dev；GPU 空闲）**：Physical Phase/Stall-Gated Dual-Expert Routing 4 臂不早停预注册目录 `v2_stuck_gated_2026-12-16/phase_gate_pilot/`，正式报告 `PG_HANDOFF_REPORT.md` 与 `pg_analysis.json`（7 强制元字段齐全）。200/200 完成，`PIPELINE_EXIT=0`，`PREREG_PG_HANDOFF.md`（sha16 `b74f2426951ecf69`）mtime 与冻结代码 sha16 全程未变，I=0 违例 0，零 dev/sealed。base succ 0.7550（easy 151/hard 49）；**同批不早停 `CBF_t0` succ 0.7250、easy_ret 0.7815、hard_rec 0.551**（全程 CBF 伤 easy 但硬恢复过半）；`ContactGate`（接触力门，中位切换 ci=16，切换率 0.96）succ 0.740（d_succ Bonf97.5 [-0.07,0.04]）、easy_ret 0.9073、hard_rec 0.2245；`StallGate`（力-停滞门+K=50 兜底，切换率 1.0、170/200 在 ci=50 兜底）succ 0.785（d_succ +0.03，95%CI [0.005,0.06]，Bonf97.5 [0.0,0.065] 下界未>0）、easy_ret 0.9934、hard_rec 0.1429，未过 `pass_primary_pareto` 主门。后续新实验须另写 PREREG、过 Gemini 氢预审并经用户确认预算，新种子段候选 `763400` 起（用前脚本复查全库 `ep_seed`）。
0j. **已收官（2026-12-27 18:07，`easy_protection_only_no_sig_succ_gain`、`pass_primary_pareto=False`；后续唯一执行路线见 §4.0 终路线锁定）**：Sparse Phase-Stall Physical Gate 4 臂不早停预注册，目录 `v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/`，正式报告 `SG_HANDOFF_REPORT.md` 与 `sg_analysis.json`（7 元字段齐全）。200/200 完成，`PIPELINE_EXIT=0`，`PREREG_SG.md`（sha16 `bc4da5fa77dc2943`）mtime 与冻结代码 sha16 全程未变，I=0 与离线复算 `switch_ci` 违例 0，零 dev/sealed。结果（+10mm，n=200）：base succ 0.735（easy 147/hard 53）；`CBF_t0`（旧 `CBF_old` 独立盆地参照，禁称力正则）succ 0.790（Δ+0.055，95%CI [-0.015,0.125] 跨 0）、easy_ret 0.8639、hard_rec 0.5849；`PhaseStallGate` 真稀疏切换（切换率 0.35、中位 ci=30.5、`unswitched_n=130`、easy 严格 I=0 保护 0.8571）但 succ 仅 0.740（d_succ +0.005，95%CI [-0.03,0.04]）、easy_ret 0.9592、hard_rec 0.1321；`Timer20` 参照 succ 0.750。证明免重训稀疏物理门在该权重对上增益不显著且不优于盲定时器，支持转入 §4.0 受控 `CBF_v2` 专家路线。
1. ~~完成并归档跨进程确定性对照诊断~~（已于 16:54 完成，见 `bplan_offline_analysis/determinism_check/DET_CHECK_REPORT.md`）（`v2_stuck_gated_2026-12-16/bplan_offline_analysis/determinism_check/`：未加锁 vs `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)`，两独立进程跑训练 seed；诊断输出若落在项目根 `u_*.jsonl`/`l_*.jsonl` 记得挪回该目录）。补完定位文档 §5.3 的确证结论。
2. **12/29–30 向导师阶段汇报材料准备**：主线为双瓶颈机制 + GateSearch 安全哨兵/FTI 降载 + 截断口径排名翻转 + 逐位协议边界；向导师/用户提两项预算决策：① `NutAssemblyRound` 第 2 任务（本机无预训练底座/离线数据/DSRL 权重，从零到 DSRL 约 10 天 GPU）是否投入；② 节前是否启动 `+5/+15mm` 零重训泛化与 Gap 3 腕力消融新预注册（候选新段 `761000–761149` / `761200–761399` 已查重 0 占用）。
3. 任何新闭环 GPU 实验**必须先冻结正式 PREREG 并经用户确认预算**；Gap 3 前须先修 `src/steer_comply/wrench_6d.py`（`ee_force` 实为 `ft_frame` 局部系非世界系，需旋转矩阵转换；`reset()` 零残余去皮零偏需改为非零残余零偏模型），不得直接改冻结脚本语义而不留测试与记录。
4. 封箱 `81000–81199` 继续封存（当前无 dev 全门达标正向候选，不报批启动）。
5. git 提交/推送须用户当场批准（12-24 后大量产物尚未提交）。

## 4.5 Gemini CLI 调用授权与成本控制（2026-12-24 23:58 用户授权）

- 本机 Gemini CLI 在 `/usr/local/bin/gemini`（软链到持久盘 `/data/coding/tools/bin/gemini`，权限 700，默认模型 `gemini-4-hydrogen` 且含代理隧道 `17890`）。API Key 持久备份于 `/data/.secrets/gemini_api_key`（权限 600），容器重建后可自动恢复。
- **用户授权**：Kimi Code 可在需要独立第二方审查时**自行后台调用 Gemini，无需每次先请示**；
  **但硬性条件是用完即关、严禁常驻**（按量计费贵）：
  1. 只能走**非交互单次模式** `gemini -p "..." --output-format text`（加 `timeout` 硬上限，审查用 `--approval-mode plan` 只读），进程出结果即自然退出；
  2. **严禁**在用户不知情下启动交互式 TUI 后挂后台不关；每次调用结束后必须 `ps` 核查确认无残留 `gemini.js` 进程；
  3. 控制审查频率与输入长度（给精炼 JSON/MD 摘要，不重复全量塞大文件，利用 prompt cache 降低 token 费），并在向用户的汇报里写明调用次数与耗时/token 概况；
  4. 本地 Python/MuJoCo 仿真与训练不花 API 费用，可照常后台跑。

## 5. DeepSeek 协作协议

- 他是同机独立审查 agent，每次开机失忆——其人设文件：`DEEPSEEK_人设文件.md`（本会话已建，状态变化时同步更新）。
- 他不能执行 Python、读不了大 jsonl、相对路径会写套娃（提醒他用绝对路径）。
- 往来文件放 `deepseek_audit/`；他的审查意见要认真逐条回（KIMI_RESPONSE.md 惯例）。

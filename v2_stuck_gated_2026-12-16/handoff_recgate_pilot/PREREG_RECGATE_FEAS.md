# PREREG（已正式冻结于 2026-12-26 16:19:25，只读）：可恢复性门控潜策略交接（Recoverability-Gate Handoff）全新纯训练段可行性预注册

> 状态：**正式冻结（2026-12-26 16:19:25，UTC+8）**。冻结前已核验目录内不存在 `recgate_branches.jsonl`、`recgate_meta.json`、`recgate_feas_analysis.json`（正式数据为 0）。已通过 Gemini 氢两次冻结前预审（终审 `VERDICT: PASS_TO_FREEZE`，见 `gemini_preflight_review.md` 与 `gemini_preflight_recheck.md`）。
> 拟冻结原则：冻结后 `PREREG_RECGATE_FEAS.md` 从此只读不编辑；正式脚本启动时记录 `prereg_mtime_epoch` 并在断点续跑与分析时断言 `<1e-3s` 未变；脚本与门参 sha256 前16 硬锁。

## 1. 立项依据与上轮 pilot 的教训（数据隔离边界）
- 上一轮纯训练 pilot `handoff_feas_pilot`（种子 `760500–760619`，已完成并预注册判 `none_pass`，见 `../handoff_feas_pilot/HANDOFF_FEAS_REPORT.md`）揭示：CBF 训好的潜 actor 在 K=20 卡阻快照上无门控接管有 `36.11%` 的 hard 恢复率，但按 baseline 失败风险分类器 `p_fail>=0.7` 放行后，端到端 `hard_rec_e2e` 仅 `0.0833`（标记 hard 转化 3/18）。事后 CPU 诊断显示 `p_fail` 与 CBF 接管恢复率呈负相关（Spearman ρ=-0.408）。
- **合规边界**：`760500–760619` 这 120 个旧种子仅用于**训练/选定新门阈值**（从“测试用门”转为“训练用数据”），此后不再作为新方案的验证集；新方案验证只在**全新未用纯训练种子 `760702–760851`** 上进行，绝不据此进 dev。

## 2. 冻结门控规则、阈值来源与种子段
- **冻结分类器与特征**：仍用冻结 `gate_clf.npz`（sha16 `01adb296e47f5134`）与冻结 `gate_features.py`（sha16 `904b17d1d4596a40`）在 `ci==K-1`（K=20）计算 `p_fail`（`clf_config.json` K 断言=20）。不重训分类器特征/权重，只反转门控决策方向。
- **新门物理覆盖范围披露**：在旧 120 训练局上，`t_cbf=0.50` 会标记 89/120 局（含 12/36 hard 与 77/84 easy），`t_adm=0.60` 标记 95/120 局（含 15/36 hard 与 80/84 easy）。因此 `p_fail<=t` 在行为上是**“剔除高失败风险尾部后的大范围放行交接”**，而非只放行少量 hard；其成败同时取决于对被放行的大比例 easy 局的保留与力安全。
- **新门规则**：在 `ci==K-1` 若 baseline 尚未成功（捕获快照，`branch_executed=True`），对变体 v 判 `flagged_v = (p_fail <= t_v)`；若 K 前已成功则回合早已结束，`branch_executed=False`、恒等 baseline。
  - `R_CBF`：`t_cbf = 0.50`（`p_fail <= 0.50` 时切 CBF actor `predict_diffused`，不加导纳）。
  - `R_CBF_ADM`：`t_adm = 0.60`（`p_fail <= 0.60` 时切 CBF actor `predict_diffused` + `NormalAdmittance(f_th=15)`）。
  - 阈值选定脚本 `select_gate_thresholds.py` 只读旧 pilot 的 `feas_branches.jsonl`（`760500–760619`），在固定网格 `0.05..1.00(step 0.05)` 上筛训练指标满足 `hard_rec>=0.25 & easy_ret>=0.94` 的 t，按 `(succ_total, easy_ret, -t)` 最大选唯一值。结果已落盘 `gate_thresholds.json`（sha16 **`9223b8c10a846550`**），`recgate_core.py` 内常量 `GATE_PARAMS_SHA16` 硬编码断言、eval 启动与 analyze 双重核验。
- **全新验证种子段**：`760702–760851` 共 **150 局**（`expected_ps` 映射 `POLICY_SEEDS[(seed-760702)%5]`，5 个 policy_seed 各 30 局），`offset_dx=+0.01`。纯训练段 `760000–760999` 内部，已核验：
  - 与分类器训练集 `760000–760499`、上一轮 pilot `760500–760619` 零重叠；
  - 与 Step2 快照库全部 5 个 pkl（共 260 快照）的 `ep_seed` 重叠 **0**（快照种子最大为 760687）；
  - 与全库 json/jsonl/md 中 `"ep_seed"` 记录扫描在 `[760702,760851]` 内命中 **0**；
  - 避开冒烟惯例段（`760900–760902`）及 Step1 冒烟 `760700–760701`；
  - `assert_rec_seed` 硬拒绝段外种子以及 dev `79500–79599`、sealed `81000–81199`（段外种子只准在 `--smoke` 下使用固定冒烟种子 `760001`(ps=2)、`760900`(ps=1) 并强制写 `force_pfail`，正式循环强制 `force_pfail=None`）。

## 3. 快照分叉、分支随机流与精确反事实协议
- 前 K=20 chunk 跑 baseline `models_base[ps].predict_diffused`（无导纳、无干预），`CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)`，启动断言 `models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy`（共享同一冻结底座实例，底座权重 `state_3000.pt` sha256 记录于 meta）。
- 在 `ci==K-1` 未成功时捕获快照（`capture_stuck_snapshot(e, ...)`，`e` 为底层未包装 env，显式传入并含 Observable 状态），同时记录 pre-K 的 `pre_fti` 与 `pre_ms`（在 `ci==K_gate-1` 分支内赋值，因果上属于 K 前信息）。baseline 原轨迹继续跑至成功或 `MAX_CHUNKS=100` 用于计算精确 baseline `oe_fti` 与 `oe_ms_peak`。
- 每条有快照的种子跑 **3 条 raw 分支**（`branch_tag ∈ {CBF, CBF_ADM, B_ADM_K}`）：均先 `restore_stuck_snapshot(e, sim, rob, None, snap)`，然后各自显式 `torch.manual_seed(branch_seed)`（其中 `branch_seed = EpisodeRNGSync.derive_seed(ps, ep_seed, RECGATE_BRANCH_SALT)`，新盐 `v2_recgate_branch_v1`），使 3 条分支共享完全相同的扩散采样随机流；分支内循环 `ci` 从 `K=20` 到 `MAX_CHUNKS-1`、遇成功早停。`NormalAdmittance(f_th=15)` 在每条分支开始时 `flt.reset()`（pre-K baseline 未开导纳，状态自洽）。分支模型分别为 `models_cbf[ps]`、`models_cbf[ps]`、`models_base[ps]`。
- **线上闭环等价前提与配对说明**：反事实与“同 seed 线上闭环门控策略”逐位等价的前提是线上实现同样在 K=20 决定交接时执行 `torch.manual_seed(branch_seed)` 重置采样流（且 K 前已成功局线上早已终止）。两变体共享同一 `p_fail` 与 baseline 轨迹构成共同随机数（CRN）配对；由于 `p_fail<=0.50` 是 `p_fail<=0.60` 的子集，两臂结果正相关下 Bonferroni M=2 校正保持保守有效。
- **反事实组装**（`assemble_counterfactual`）：
  - `handoff_R_CBF`：`flagged_R_CBF` 为真时用 `branch_CBF_raw`（`oe_fti = pre_fti + branch_fti`，`oe_ms_peak = max(pre_ms, branch_ms)`，success 用分支 success）；为假时逐字段等于 baseline（`I=0` 恒等）。`branch_executed=False` 时强制 `flagged=False`。
  - `handoff_R_CBF_ADM`：同理用 `branch_CBF_ADM_raw` 与 `flagged_R_CBF_ADM`。
  - 预注册**描述性对照**（不占主检验族 M）：`cf_U_CBF`（所有到 K 未成功者一律切 CBF actor 的精确反事实 = 各 raw 分支结果）与 `cf_U_ADM_K`（所有到 K 未成功者一律用 baseline actor + `NormalAdmittance(15)` 从 K 起执行，即“K 后 adm15”参照）。二者均由相同 raw 分支组装、零额外仿真。

## 4. 预注册指标、两级门与推进规则（先于新数据冻结）
- 主候选集合 `VARIANTS = ["R_CBF", "R_CBF_ADM"]`，`M_CAND = 2`。配对 bootstrap：`B=10000, boot_seed=20261226`，一次性生成共享 `idx`（形状 `(10000,150)`）供 baseline、两变体与描述对照共同使用（同 seed 行同进退）。
- `easy` = 本 150 局 baseline 成功子集，`hard` = baseline 失败子集。指标基于 `handoff_{v}` 反事实序列：`succ_total`、`hard_rec_e2e`（附 Wilson 95% CI）、`easy_ret`、`marked_hard_conv`（`flagged_v` 标记 hard 上的条件成功率）、配对 `d_succ` 95% CI、`d_fti` 与 `d_ms_peak`（Bonferroni M=2 双侧 **97.5% CI [1.25%, 98.75%]**，另报普通 95% CI）。
- **`pass_succ_feas`** := `hard_rec_e2e >= 0.25` 且 `easy_ret >= 0.92` 且 `succ_total >= base_succ_rate + 0.02`（点估计）。
- **`pass_full_feas`** := `pass_succ_feas` 且 `d_fti` Bonf 97.5% CI 上界 `< 0` 且 `d_ms_peak`（全程含 pre_ms）Bonf 97.5% CI 上界 `< 0`。
- **补充参考标志（非主门放宽）**：`pass_g1_adm_fromK_ref_plus05_supplementary = (succ_total >= mean(cf_U_ADM_K.success) + 0.05)`。明确披露 `cf_U_ADM_K` 只是“K=20 后切 adm15”的反事实参照，不等于从 `t=0` 全程 adm15；导师 G1 的 `>= succ(adm15 全程)+0.05` 原项留待 dev 阶段若获批时跑真全程 `adm15` 臂核验。
- **推进规则（与上轮同等严格，绝不自动碰 dev）**：
  - 仅当 `full_ok = [v for v in VARIANTS if pass_full_feas[v]]` 非空时，在 `full_ok` 内按 `(hard_rec_e2e, easy_ret)` 最大选唯一 `selected_for_dev_candidate`，`w_key="has_full_candidate"`；**仍须用户单独批准并另写 dev 预注册**才可跑一次 dev `79500–79599`，dev 全过后还须用户批准才碰 sealed `81000–81199`。
  - 若仅有 `pass_succ_feas`（`succ_only` 非空）：`selected=None`，`w_key="only_succ_feas"`，如实报告成功率信号与 G3 缺口，不碰 dev；若要调阈值/换特征只能另起全新纯训练段预注册，严禁用 `760702–760851` 同批数据调参后当确证。
  - 若两者皆空：`selected=None`，`w_key="none_pass"`，如实封存负结果，不碰 dev/sealed。

## 5. 测试、冒烟、防错守卫与代码指纹（预审 Blocker/Minor 已修复并复验）
- 正式开跑前纪律：**Gemini 氢模型代码+协议只读预审在 PREREG 冻结前完成**；单测 4/4 与 analyze `--self-test` 已通过（修完预审 Blocker 后复验）。
- `--smoke`（在独立 `smoke_records.jsonl` 以 `"w"` 重写，不碰正式文件）：
  1. `(seed=760001, ps=2, force_pfail=0.99)` → 断言有快照且两变体均未标记、`handoff` 逐字段等于 `base`（I=0）；
  2. `(seed=760001, ps=2, force_pfail=round((t_cbf+t_adm)/2, 6))` → 当 `t_cbf<t_adm` 断言 `R_CBF=False, R_CBF_ADM=True`（覆盖两变体标志分叉路径）；
  3. `(seed=760900, ps=1, force_pfail=0.01)` → 两变体均标记，覆盖完整交接路径。
  并对第 2 行完整重跑 `make_row`（含 3 条 raw 分支）断言**除 `elapsed_s` 外整行 dict 完全相等**，断言共享底座 `is` 为 True 后输出 `RECGATE_SMOKE_PASS`。
- 防错守卫：`gate_thresholds.json` sha16 硬断言；正式要求 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 PREREG 存在、且 `recgate_feas_analysis.json` 不存在才允许运行（跑完分析后拒绝重跑）；`recgate_meta.json` 已存在时断言脚本/core 哈希与门参 sha 一致且 PREREG mtime 不变，再按 `ep_seed` 断点跳过已完成行。analyze 运行前断言 `meta` 中 run/core/analyze/gate_params 的 sha16 与当前文件实际 sha16 完全一致，且逐行重算 `flagged` 与 JSONL 记录一致。
- 正式报告 7 个强制元字段齐全（`study_type`、`seed_segment`、`dev_exposure_count`、`determinism_mode`、`code_and_ckpt_sha256_16`、`metric_scope`、`falsification_rule`），跑完由 Kimi 用 `ledger/build_ledger.py` 登记总账并重跑校验（不由仿真脚本直接改 ledger）。

### 冻结代码与参数指纹（sha256 前16）
| 文件 | sha256 前16 |
|---|---|
| `eval_recgate.py` | `fd67ae2c0c3904c2` |
| `recgate_core.py` | `3dcb3a2e7e98f46a` |
| `analyze_recgate.py` | `3b2ae71f8c03d517` |
| `test_recgate_unit.py` | `c29b516e11c96118` |
| `select_gate_thresholds.py` | `62191483fd5a0af2` |
| `gate_thresholds.json` | `9223b8c10a846550`（代码内硬断言） |

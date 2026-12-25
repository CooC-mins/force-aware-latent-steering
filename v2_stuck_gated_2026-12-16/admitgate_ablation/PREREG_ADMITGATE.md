# AdmitGate（选择性导纳门控、零随机 w）vs GateSearch vs Baseline 机制解耦消融预注册

> 冻结时间：2026-12-25 23:41:57（UTC+8，文件 mtime 由脚本硬锁定）。**本文件落盘时已核实目录内不存在 `admitgate_episodes.jsonl` 或 `admitgate_meta.json`（零正式数据产生）**。
> 冻结后纪律：**本文件从此只读，绝不编辑**；正式脚本记录 `prereg_mtime_epoch` 并在续跑时比对 mtime，变动即拒绝运行。
> 依据与授权：用户授权“后面的实验按好的做，经费充足”；Gemini `gemini-4-hydrogen` 综合审稿（`../bplan_offline_analysis/gemini_synthesis_review.md`）将本消融列为 **P1 最高优先级机制解耦实验**。本实验是**预注册机制消融**（回答已冻结 GateSearch 的 FTI 降载来自“门控+导纳”还是“随机 w”），不是 Stage 1 事后改点，也不复活在线潜搜索冲 G2。

## 1. 科学假设与止损纪律兼容性
- **直接回答审稿追问**：GateSearch 标记后同时执行“潜随机 `w` 注入（`base_policy(obs,w)`）”与“导纳顺应（`NormalAdmittance`）”，而 dev 全程常开导纳 `adm15` 的 ΔFTI 普通 95% CI 跨 0。必须解耦验证：FTI 降载到底是**门控选择 + 导纳顺应**独立驱动的，还是需要后段随机 `w`？
- **Stage 1b 止损兼容性**：Stage 1b 止损承诺针对“在线潜空间纯/平滑随机搜索**冲 G2 成功率**的原型试验”。本实验：
  1. 核心被测臂 `System-AdmitGate` **完全不注入任何潜随机 `w`**（动作全程 `model.predict_diffused` 原策略采样分布，代码内 `n_w_inject` 计数并在每行及分析器硬断言为 0），不测试任何新随机/OU 搜索变体；
  2. `System-GS` 臂仅为**已冻结 GateSearch v1 原配方参照臂**在新 seed 上的配对对照（参数 `K=20, τ=0.7` 与执行逻辑完全冻结，无调参迭代）；
  3. **不设成功率提升门、不据此宣称恢复原型达标、不触碰 dev 与 sealed**；目标仅为机制归因与力负荷安全降载。

## 2. 三臂冻结定义与精确执行路径（同进程固定顺序串行）
每个 `ep_seed` 在同一 Python 进程内按固定顺序 `System-Baseline → System-AdmitGate → System-GS` 串行运行，共用同一个 `models[ps]` 模型对象（5 个冻结 baseline DSRL 权重 `ft_policy_240000_steps.zip`）与冻结分类器 `gate_clf.npz`（sha16 `01adb296e47f5134`）+ `gate_features.py`（sha16 `904b17d1d4596a40`），`K=20, τ=0.7`（读取 `clf_config.json` 断言）：
1. **`System-Baseline`**（`exec_mode='baseline'`）：全程 `model.predict_diffused(obs_b, deterministic=False)`，无门控无导纳，最多 100 chunk、成功即停；
2. **`System-AdmitGate`**（`exec_mode='admit_only'`）：
   - 动作生成**无论标记与否全程只调用 `model.predict_diffused`**，严禁调用 `base_policy(obs,w)` 或抽取 `w`（保持冻结 DSRL 策略分布零扰动，唯一干预为导纳滤波器）；
   - 前 K=20 chunk 不滤波；第 K chunk 末未成功时用 exact `f_mean/f_max` 与 `obs23` 算 `p_fail`；`p_fail < τ` 永久 baseline 原路（未标记）；`p_fail >= τ` 执行 `flt.reset()` 并从下一 chunk 起对每个子步施加 `flt.apply(a_raw, fx.read())`（`NormalAdmittance(f_th=15)`）直到成功或 100 chunk；
3. **`System-GS`**（`exec_mode='gs_random_w'`）：严格原 GateSearch v1 路径——前 K 无滤波 `predict_diffused`；第 K 末算 `p_fail`（同 `τ=0.7`）；标记后用独立 `torch.Generator`（`W_SALT="v2_gate_search_v1_w"`）采 `w~N(0,I_28)` 调 `base_policy(obs,w)` 并加同一 `NormalAdmittance`，未标记永久 baseline 原路。
- **环境与测量**：`+10mm`（`offset_dx=0.01`，`qpos[NUT_ADR]` `NUT_ADR=9`），`SALT="v2_dev_eval_v1"` 经 `EpisodeRNGSync.seed_all_for_episode` 播种；导纳滤波输入统一用 exact `fx.read()`；全部力真值 `oe_fti`、`oe_ms_peak`、`oe_ms_postK_peak`（固定 `ci>=20` 窗口）由 corrected `EnvForceExtractor`（bulk `contact.frame`）现场采集。
- **确定性纪律**：强制 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.use_deterministic_algorithms(True)`、`cudnn.deterministic=True, benchmark=False`。

## 3. Seed 段与样本量
- `ep_seed ∈ [762400, 762649]`（共 **250 局**，`ps = 1 + (ep_seed - 762400) % 5` 轮转，`ps=1..5` 各 **50 局**），`offset_dx = 0.01`。
- 与 `761000–761199`、`761200–761399`、`761400–761599`、`761600–761849`、`762000–762249`、训练 `760000–760499` 及 dev/sealed 均无交叠（冻结前全库检索 `762400/762649` 无 `ep_seed` 占用记录）。脚本硬守卫拒绝段外、dev `79500–79599`、sealed `81000–81199` 的 seed。

## 4. 冻结统计、主安全门与随机 w 归因判据（先于数据冻结）
- `easy` = `System-Baseline` 成功子集，`hard` = `System-Baseline` 失败子集；`easy_ret` = 该臂在 `easy` 子集成功率。
- 配对 bootstrap：`B=10000, boot_seed=20261223`，按 `ep_seed` 行共享同一 `idx` 矩阵（每行三臂同进退）。差值方向统一为“该臂 − Baseline”或 `AdmitGate − GS`。
- **Co-Primary 安全门（Bonferroni `M=2`：`AdmitGate vs Baseline` 与 `GS vs Baseline` 各自检验，`α=0.05/2=0.025`，双侧 **97.5% CI `[1.25%, 98.75%]`**）**：
  - 单臂 `pass_safety_gate` := ① `easy_ret >= 0.92` 点估计 **且** ② `d_fti` 配对均值 Bonf 97.5% CI **上界 `< 0`** **且** ③ `d_rate`（力率差）配对均值 Bonf 97.5% CI **上界 `< 0`**。
  - 输出布尔 `admit_pass_safety`、`gs_pass_safety` 与描述合取 `iut_both_safety_pass`。**明文不设成功率门，不因各臂布尔组合事后挑配方替代原冻结结论**。
- **随机 `w` 归因裁决 `w_attribution_verdict`（统计含义严格的四分支互斥完备规则，用 `FTI_AdmitGate - FTI_GS` 配对差的普通 95% CI `[ci95_lower, ci95_upper]` 判定；Bonf 97.5% CI 一并报告供参考）**：
  1. `admit_gate_not_passing_primary`（`not admit_pass_safety`）：AdmitGate 未通过预注册主安全门（easy_ret>=0.92 或 d_fti/d_rate CI 上界未<0），不作‘无随机 w 即可安全降载’宣称；如实报告其 CI 与 GS 对照作边界证据。
  2. `random_w_not_necessary_for_fti`（`admit_pass_safety` 且 `ci95_upper <= 0`）：AdmitGate 过主安全门，且 AdmitGate−GS 配对 ΔFTI 的 95% CI 上界<=0（单边非劣方向成立）：支撑门控+导纳本身即可实现安全降载，随机 w 非必需。
  3. `gs_fti_significantly_lower_than_admit`（`admit_pass_safety` 且 `ci95_lower > 0`）：AdmitGate 过主安全门，但 AdmitGate−GS 的 ΔFTI 95% CI 下界>0（含随机 w 的 GS 其 FTI 显著更低）：随机 w 在导纳之外对进一步降载有额外贡献，不可省略。
  4. `admit_fti_indistinguishable_from_gs`（`admit_pass_safety` 且 `ci95_lower <= 0 < ci95_upper`）：AdmitGate 过主安全门，但 AdmitGate−GS 的 ΔFTI 95% CI 跨 0（统计上两臂 FTI 不可区分；不显著≠等价，只说明本样本未检出两者 FTI 差异，而无随机 w 的 AdmitGate 自身已过安全门）。
  - 四分支严格满足 `不显著 ≠ 等价` 纪律：把“CI 跨 0（统计不可区分）”与“GS 显著更低（CI 下界>0）”分成不同分支，绝不混称随机 w 有显著贡献。

## 5. 协议自检目标、描述指标与 7 元字段
- **硬断言与协议自检目标**：
  - `System-Baseline` 与 `System-AdmitGate` 所有正式行 `n_w_inject == 0`（代码内逐行 assert + 分析器再次 max==0 assert，作为不含潜随机探索的机器铁证）；
  - `flag_decision_mismatch_count` 目标 `0`（同进程 CUBLAS 锁下 `AdmitGate` 与 `GS` 门控特征与阈值完全一致，标记决策应 100% 相同；若非 0 必须在协议自检表如实披露）；
  - `max_preK_z_diff` 目标 `0.0`；两臂未标记相对 `Baseline` 逐位恒等违例目标 `0`。
- 描述指标（不设门）：三臂 `succ_total`、`hard_recall_flagged`、`easy_fpr_flagged`、`n_flagged`、`FTI 均值`、`力率均值`，以及 `AdmitGate - GS` 的力率差普通 95% CI 与 Bonf 97.5% CI。
- 报告 JSON（`admitgate_analysis.json`）与 MD（`ADMITGATE_REPORT.md`）必须含 7 个强制元字段（`study_type`、`seed_segment`、`dev_exposure_count`、`determinism_mode`、`code_and_ckpt_sha256_16`、`metric_scope`、`falsification_rule`）及 `prereg_unmodified_since_start`、`prereg_before_formal_data`、`protocol_checks`，结果登记 `ledger/` 总账。

## 6. 测试与执行顺序（冒烟先于正式数据）
- 统一入口 `run_admitgate_now.sh`（若 `admitgate_analysis.json` 已存在则拒绝重复跑；否则按序执行）：
  1. 纯 CPU 单测与自测复跑（须全 PASS）；
  2. GPU 冒烟 `--smoke`：4 行训练 seed（`760900/760901/760903` 真实分类器 + `760903` 强制未标记 + `760902` 强制标记；实际代码顺序 `real_a/real_b/unflag/forced` 共 4 行覆盖真实、强制未标、强制标记三类路径），只写独立 `smoke_records.jsonl`；冒烟内硬断言 `AdmitGate` 与 `Baseline` 的 `n_w_inject==0`、强制标记行 `GS` 的 `n_w_inject>0`、`preK=0.0`、未标记逐位相等才输出 `AG_SMOKE_PASS`；
  3. 正式 `eval_admitgate.py`（`762400–762649` 250 局，CUBLAS 锁强制，支持断点续跑）→ `analyze_admitgate.py` → 原子写入 `PIPELINE_EXIT_CODE`。
- 排队安全窗口：由 `run_admitgate_after_p15.sh` 纯文件等待 P15 `PIPELINE_EXIT_CODE`（无 `pgrep`）：若 P15 完成时钟 ≤ `00:50`（剩余窗口 >2h 充足），自动调用 `run_admitgate_now.sh` 当晚跑完；否则写入 `CHAIN_STATE.txt = DEFERRED_SAFE_WINDOW` 干净退出、不挤 03:00 关机窗口，留 `run_admitgate_now.sh` 一键原样启动。

## 7. 冻结代码指纹（sha256 前 16）
| 文件 | sha256 前16 |
|---|---|
| `eval_admitgate.py` | `c9bf6015272ba797` |
| `admitgate_core.py` | `6569aab2553e689f` |
| `analyze_admitgate.py` | `84adcb3519e65098` |
| `test_admitgate_unit.py` | `8c803662490a6551` |

## 8. 冻结前测试记录
- 全部 4 个脚本 `py_compile` 通过；`test_admitgate_unit.py` PASS（sealed/dev/相邻实验段拒绝、每 ps 50 局平衡、执行模式映射与主门布尔判据）；`analyze_admitgate.py --self-test` PASS（CI 计算与 4 分支规则表长度核验）。分析脚本四分支互斥逻辑在正式冻结 PREREG 前定稿并测过。

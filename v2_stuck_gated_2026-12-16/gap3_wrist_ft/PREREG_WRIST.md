# Gap 3 腕力传感器非理想下 GateSearch 安全分流鲁棒性闭环预注册

> 冻结时间：2026-12-25 18:42:51（UTC+8，文件 mtime 精确记录）。**本文件落盘时已核实目录内不存在 `wrist_train_episodes.jsonl`、`wrist_eval_episodes.jsonl` 或 `wrist_r2_config.json`（零正式训练采集数据与零正式闭环数据产生）**。
> 冻结后纪律：**本文件从此只读，任何文字/勘误一律另立独立 AMENDMENT 文件，绝不再编辑本文件**。W1/W3 正式脚本在启动与续跑时记录并硬比对 `prereg_mtime_epoch`，发现 mtime 变动即拒绝运行。
> 路线与用户授权：B 计划支柱 2（安全哨兵模块在传感非理想下的鲁棒性边界，`docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md` §5.4）；用户 2026-12-25 明确回复“**A，gogogo**”授权预注册+单测通过后自动接在 CBF 对照之后今晚跑完。Gemini `gemini-4-hydrogen` 前序审查建议见 `../bplan_offline_analysis/gemini_bplan_review_report.md`。
> 本实验**不冲击 G1/G2 恢复门、不做在线潜搜索新变体迭代、不触碰 dev `79500–79599` 或 sealed `81000–81199`**。

## 1. 科学问题与范围边界
- **问题**：GateSearch v1 分类门原本读精确接触力 `oe_sum_pegenv` 的 `f_mean/f_max` 统计。换用**模拟腕部六维力传感器**（局部读数旋转到世界系、含非零残余去皮零偏、高斯噪声、50ms 延迟）提供标量力特征后，三种适配策略能否保持“保护 easy + 降低接触力积分/力率”的安全哨兵能力？
- **范围隔离（单变量声明）**：本实验隔离的是**门控决策输入特征的传感非理想性**。所有被标记进入搜索的分支里，`NormalAdmittance(f_th=15)` 导纳滤波所读的力**统一保持 exact `fx.read()`**（不让导纳控制器本身也吃腕力误差）；这样 `Exact-GS` / `R1c` / `R2` 之间的差异**只来自门控特征与门控阈值（何时标记）**，不混入导纳方向/增益变化。导纳控制器自身在腕力误差下的表现留作明确局限与未来工作。所有物理力真值 `oe_fti`、`oe_ms_*` 一律由 corrected `EnvForceExtractor`（bulk `contact.frame`）现场测量，与传感器输入通道完全分离。

## 2. 冻结腕力传感器模型（新模块，不改动 Step2 冻结 `wrench_6d.py`）
- 实现文件：`wrist_sensor_model.py` 的 `WristSensorModel6D`（sha16 见 §8）。已核实 robosuite `robot.ee_force/ee_torque` 来自 MuJoCo `<force site="ft_frame">` 传感器（`ft_frame` 局部坐标系）：
  - 坐标转换：`F_w = R_world_ft @ F_local`（`R_world_ft` 取 `sim.data.site_xmat[gripper0_ft_frame]`）；力矩先旋转到世界系再按参考点平移到 `eef_site` 原点：`M_ref = M_ft_w + (p_ft - p_ref) × F_w`；
  - 去皮协议：严格跟随 baseline 初始流程（`seed_all_for_episode` → `q[NUT_ADR]+=0.01` → `sim.forward()` → **标准 1 步 `env.step(np.zeros(7))`**），在该步之后立即以**无噪原始世界系读数单点建基准** `tare_now=True`（**不额外插入任何 `env.step` 物理步**，因此不改变 baseline 预-K 轨迹，也不污染 baseline 与 Exact-GS 的逐位一致性）；
  - 冻结参数（`SENSOR_PARAMS`）：`{"f_noise_std": 0.5, "t_noise_std": 0.03, "bias_f_std": 0.8, "bias_t_std": 0.03, "delay_steps": 1, "tare_settle_samples": 1}`（已实测环境 `control_freq=20`，1 个 control step = 0.05s，故 `delay_steps=1` 精确等于 **50 ms**；`tare_settle_samples=1` 仅作兼容字段，实际走单点 `tare_now=True`）；
  - 每回合残余去皮零偏：每回合 `reset_for_episode` 从独立 `np.random.Generator` 采一次 `b_f ~ N(0, 0.8²)`（3 轴）与 `b_t ~ N(0, 0.03²)`（3 轴），**回合内恒定、跨回合独立、严禁清零**，与逐步高斯噪声相加后进入整数步延迟队列（首步输出零向量队列初值）；
  - 随机流隔离与配对：传感器随机流使用显式 `np.random.default_rng(derive_seed(ps, ep_seed, SENSOR_SALT="v2_gap3_wrist_sensor_v1"))`，**4 个臂在同一 `(ps, ep_seed)` 上使用完全相同的传感器随机种子序列**（配对噪声/零偏实现），且从不消耗 numpy/torch 全局随机状态（单测已证全局 `np.random` 状态不变）。

## 3. 门控标量力特征口径与分类器规则
- 每个物理控制步算腕力标量 `w_f = ||F_world||`（三轴范数，单位 N，对方向符号约定不敏感）。每个 chunk（4 个 control step）算 `wf_mean = mean(w_f)`、`wf_max = max(w_f)`；在腕力特征字典中**仅替换** `f_mean` 与 `f_max` 两项，其余 `obs23`、`eef_z`、`disp_mm` 与 exact 臂完全一致（共 82 维，仅力统计 6 维来源改变）。
- **臂 1 `Baseline`**：`baseline_seed{ps}` 原版权重纯 `predict_diffused(deterministic=False)` 滚动，无导纳无门控（同样步进传感器但不使用其读数，验证零副作用）。
- **臂 2 `Exact-GS`**：同一 baseline 权重 + 原冻结分类器 `gate_clf.npz`（sha16 `01adb296e47f5134`）+ 原 `gate_features.py`（sha16 `904b17d1d4596a40`），`K=20, τ=0.7`，力特征用 exact `oe`（理想力传感对照）。一旦被标记，搜索流 `w` 用独立 `torch.Generator`（`W_SALT="v2_gate_search_v1_w"`）+ `NormalAdmittance`（exact 力输入）。
- **臂 3 `R1c`（冻结分类器权重 + 训练段仿射尺度校准）**：
  - 在 W1 训练数据上，对前 `K=20` 个 chunk 的所有配对样本分别拟合最小二乘直线 `exact_f_mean ≈ a_m * wf_mean + b_m` 与 `exact_f_max ≈ a_x * wf_max + b_x`（`np.polyfit(..., 1)`，断言 `a_m>0, a_x>0`）；
  - 在线闭环中 R1c 把腕力 `f_mean/f_max` 经该 `(a,b)` 变换后调用原 `extract_features`，**仍喂原冻结 `gate_clf.npz` 与固定 `K=20, τ=0.7`**（分类器权重与阈值均不改）。
- **臂 4 `R2`（腕力特征训练人口 OOF 重训分类器）**：
  - 在 W1 的 `chunks_wrist` 上**逐行复用冻结 `train_gate_clf.py`**（运行时硬断言其 sha16 == `35a878737f69322b`）的 `fit_logreg`、`predict_proba`、`surrogate_metrics` 与网格：`K_GRID=[20,25,30]`、`REG_GRID=[0.0005,0.002,0.01]`、`TAU_GRID`（0.05..0.95 步长 0.05），5 折按 `policy_seed` leave-one-policy-seed-out；选参 tier 规则与原脚本完全一致（优先 `easy_ret_est>=0.95` 池，其次 `>=0.93`，否则全池最大 proxy；池内按 `(proxy, hard_rec_est, K, reg)` 取 max）；
  - 选出的 `(K_b, reg_b, τ_b)` 用全训练人口拟合最终 `wrist_clf.npz` 并写入 `wrist_r2_config.json`（同时钉死 `wrist_clf.npz` 与 `affine_calib.json` 的 sha256 前16 与 PREREG 哈希/mtime）。
  - 闭环 R2 使用其自身冻结的 `K_b, τ_b`（明确披露：R2 通过训练段 OOF 自适应选 K/τ，而 Exact-GS 与 R1c 固定 K=20/τ=0.7，这是“重训适配”与“免重训校准适配”两条部署路线的本质差异）。跨臂物理峰值统计窗口 `oe_ms_postK_peak` **统一固定为 `ci >= 20`**，不受 `K_b` 影响。
- **R1（原始腕力不校准直接喂冻结分类器）闭环免跑理由**：标定诊断已发现腕力模长有大幅运动/惯性背景导致严重尺度失配，为避免浪费闭环算力，R1 只做 W2 在训练人口上的**离线 logit 压力表**（`wrist_offline_stress.json`，明确标注为训练人口非 OOF 描述性压力测试），正式闭环只比 `Baseline / Exact-GS / R1c / R2` 四臂。
- **防偷看守卫**：W2 脚本在写任何模型前硬检查：若正式闭环 `wrist_eval_episodes.jsonl` 已存在或 `wrist_r2_config.json` 已存在则**立即拒绝运行**（单次冻结，不可重训覆盖）；W3 正式启动记录并断言 W2 冻结时间戳早于 W3 meta 创建时间。

## 4. Seed 段与 W1/W3 执行协议
- **W1 训练段采集**：`ep_seed ∈ [760000, 760499]`（共 **500 局**，`ps = 1 + (ep_seed - 760000) % 5` 轮转，`+10mm`，严格 baseline 协议 `predict_diffused`、无滤波、成功即停、上限 100 chunk），保存全部 chunk 的 `chunks`（exact 特征字典）与 `chunks_wrist`（腕力特征字典）。硬拒绝 dev/sealed。
- **W3 闭环正式评测段**：`ep_seed ∈ [761200, 761399]`（共 **200 局**，`ps = 1 + (ep_seed - 761200) % 5` 轮转即 `ps=1..5` 各 **40 局**，`+10mm`）。该段与实验① `761000–761199`/`761400–761599`、CBF 段 `761600–761849`、W1 `760000–760499` 及 dev/sealed **全部无交叠**（启动前已全库查重 0 既有 `ep_seed`），脚本硬守卫拒绝越界与重叠 seed。
- **同进程确定性执行**：W3 每个 `ep_seed` 在同一进程内严格按 `Baseline → Exact-GS → R1c → R2` 固定顺序串行运行（同一 `models[ps]` 对象，各臂独立 `seed_all_for_episode` 重置全局流）；强制 `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.backends.cudnn.deterministic=True` + `torch.use_deterministic_algorithms(True)`。支持按 `ep_seed` 断点续跑（带代码哈希与 PREREG mtime 校验）。

## 5. 冻结统计与通过判据（先于数据冻结）
- `easy` = 同 seed `Baseline` 成功子集，`hard` = 同 seed `Baseline` 失败子集。`easy_ret` = 该臂在 `easy` 子集上的成功率。
- 配对 bootstrap：按 `ep_seed` 行重采样，`B=10000, boot_seed=20261223`，全部指标共享同一 `idx` 矩阵（每行四臂同进退）。差值方向统一为“该臂 − Baseline”。
- **多重比较校正**：两个腕力传感臂 `R1c`、`R2` 各为 **co-primary 端点**（Bonferroni `M=2`，`α=0.05/2=0.025`，双侧 **97.5% CI，分位点 `[1.25%, 98.75%]`**）。
- **单臂主门 `pass_wrist_safety`（以下 3 项全过）**：
  1. `easy_ret >= 0.92`（点估计，沿用 GateSearch/实验① 冻结 easy 点门）；
  2. 配对 `d_fti`（`oe_fti` 差）Bonferroni 97.5% CI **上界 `< 0`**；
  3. 配对 `d_rate`（单位时间力率 `oe_fti/(n_chunks*ACT*DT)` 差）Bonferroni 97.5% CI **上界 `< 0`**。
- **四种互斥完备总裁决与固定结论措辞**（由代码 `analyze_wrist_ablation.py` 直接输出，不事后改写）：
  1. `both_R1c_and_R2_pass`：措辞：两种适配路线（R1c 仅训练段仿射校准+冻结分类器权重、R2 腕力特征重训）均在 realistic 腕力噪声/残余零偏/50ms 延迟下达到 easy 保留与 FTI/力率双降载门：支撑 GateSearch 门控机制对非理想腕力传感具有可部署鲁棒性。
  2. `only_R1c_pass`：措辞：仅 R1c（不重训分类器权重、仅仿射尺度校准）过门而 R2 未过：支持用极低成本尺度校准将冻结门控迁移到非理想腕力传感，但重训路线在本样本量下未同时达标；结论限定于 R1c 适配路径。
  3. `only_R2_pass`：措辞：仅 R2（训练段腕力特征重训）过门而 R1c 未过：说明腕力传感下门控需要基于腕力数据重新学习决策边界（仅尺度校准不足），结论限定于 R2 适配路径。
  4. `neither_pass`：措辞：R1c 与 R2 均未同时达到 easy 保留与 FTI/力率双降载主门：如实报告为传感非理想下门控鲁棒性的负结果边界，论文须收缩 GateSearch 安全哨兵在非理想腕力传感下的宣称（即使保留 exact-force 降载结论）。
- **协议自检目标**：每个门控臂相对 `Baseline` 的未标记逐位恒等违例数 `unflagged_mismatch_count == 0`、前 20 chunk 全精度 `max_preK_z_diff == 0.0`（因各臂决策均在完成 chunk 索引 `0..19` 后，前 20 chunk 为所有 K≥20 臂的共同物理前缀）。若不为 0 须在报告中如实披露并排查，不得隐藏。

## 6. 次要/描述性指标（不作通过门）
- 各门控臂 `succ_total`、`n_flagged`、相对 Baseline `hard` 的 `hard_recall_flagged`、`easy_fpr_flagged`；
- 腕力臂相对 `Exact-GS` 的配对衰减差 `d_fti_vs_ExactGS_ci95` 与 `d_rate_vs_ExactGS_ci95`（普通 95% CI）及 `d_ms_postK_bonf975`（post-K `oe_ms` 峰值差，Bonf 97.5% CI）；
- W2 训练人口离线压力表（`exact` vs `R1_raw_wrist` vs `R1c` 的标记率、`hard_recall`、`easy_fpr`、平均 `p_fail`）。

## 7. 报告 7 个强制元字段与执行顺序（冒烟先于各段正式数据）
正式报告 JSON 与 `WRIST_ABLATION_REPORT.md` 必须含：`study_type`、`seed_segment`、`dev_exposure_count`（新 dev 仿真为 0）、`determinism_mode`、`code_and_ckpt_sha256_16`、`metric_scope`、`falsification_rule`，外加 `prereg_unmodified_since_start`、`frozen_models_before_closed_loop` 布尔核验与 sealed 未触碰声明。

**自动链执行顺序**（`run_wrist_after_cbf.sh`，只通过 CBF 原子写入的 `PIPELINE_EXIT_CODE` 文件存在与否等待，不使用任何 `pgrep`）：
1. 等 CBF `PIPELINE_EXIT_CODE` 文件出现；
2. **W1 训练段冒烟**：`--smoke` 在 `760900/760901`（正式 500 训练 seed 之外）各跑 1 局，只写独立 `smoke_train_wrist.jsonl`，必须输出 `W1_SMOKE_PASS` 才继续；
3. **W1 正式采集**（500 局）→ **W2 CPU 校准与 R2 训练**（生成冻结 `wrist_r2_config.json` / `wrist_clf.npz` / `affine_calib.json` / `wrist_offline_stress.json`）；
4. **W3 闭环冒烟**：用真实冻结分类器在训练 seed `760900/760901/760902` 上跑 4 行（3 行真实分类器决策 + 1 行 `force_flag=True` 强制所有门控臂走搜索分支，保证四个臂的标记/未标记代码路径全部走通并落盘组装），只写独立 `wrist_smoke_closedloop.jsonl`；全部 pre-K 差为 0 且未标记逐位相等才输出 `WRIST_SMOKE_PASS`，否则链条终止不写正式数据；
5. **W3 正式闭环**（200 局 × 4 臂）→ **W4 统计分析**生成 `wrist_analysis.json` 与 `WRIST_ABLATION_REPORT.md`，原子写入 `PIPELINE_EXIT_CODE`。
- 冒烟记录另写入独立 `SMOKE_AND_LAUNCH_RECORD.md` 备查，不改本 PREREG 原文。

## 8. 冻结代码指纹（sha256 前 16）
| 文件 | sha256 前16 |
|---|---|
| `wrist_sensor_model.py` | `e11273fe6ae40a04` |
| `wrist_exp_core.py` | `9adbd4507f62fe9d` |
| `collect_wrist_train.py` | `2ca3fac24c5b23f0` |
| `train_wrist_clfs.py` | `8c8d62cdc145852a` |
| `eval_wrist_ablation.py` | `5390cb4bd730d555` |
| `analyze_wrist_ablation.py` | `ae41d6011838ec8e` |
| `test_wrist_exp_unit.py` | `f7f3ee0412b1d6d3` |

外部引用冻结哈希（运行时断言）：`gate_clf.npz` = `01adb296e47f5134`，`gate_features.py` = `904b17d1d4596a40`，`train_gate_clf.py` = `35a878737f69322b`。

## 9. 冻结前测试记录
- `py_compile` 6 个模块脚本全部通过。
- 既有传感器模型单测 `test_wrist_sensor_model.py` **5/5 PASS**（局部→世界旋转与力矩参考点平移手算、残余零偏非零且回合内恒定且同种子复现、50ms 延迟精确、不消耗全局 RNG）。
- 新增纯 CPU 单测 `test_wrist_exp_unit.py` **3/3 PASS**（训练/评测 seed 硬守卫与每 ps 40 局平衡、仿射参数精确恢复与仅替换 `f_mean/f_max` 字段、主门布尔判据）。
- `analyze_wrist_ablation.py --self-test` **PASS**。
- 开发过程中两次单测失败均系**测试输入笔误**（测试拒绝名单误放入合法边界 `760499`、把二元 `[lo,hi]` 参数误传三元组），均当场修正测试后复测通过；传感器与特征替换实现逻辑未因测试失败改动。

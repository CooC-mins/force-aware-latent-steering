# PREREG：Controlled-OE-DSRL B1（1-seed 暖启动受控力专家单策略/路由固定顺序裁决）预注册

> 状态：**预审用冻结前草稿（含 2 个预检占位符 `4420ae0cf04a56d4` 与 `F_TH=4.0, DELTA=4.0, BETA=0.04, PEN_CAP=0.6`，预检完成后机械替换并核验后才 `chmod 444` 冻结）**。
> 正式数据文件 `b1_meta.json`、`b1_train_done.json`、`b1_episodes.jsonl`、`b1_analysis.json`、`formal_train_ps1` 在本文件冻结前均不存在（`verify_freeze_ready.py` 硬断言）。
> 终路线锁定声明（用户 2026-12-27 批准并明确“不再变动”）：本实验为锁定终路线 **`Controlled-OE-DSRL`** 的第一阶段 B1。预算批准：B1 最多 2 轮、两轮合计 GPU 硬上限按本地实测修正约 **18 小时**（第 1 轮含预检 ~0.2h + 训练 ~3.3h + 评测 ~4.9h ≈ 8.5h；第 2 轮仅在第 1 轮 `winner=None` 触发时才另立 PREREG 并仅用全新预留段 `764800–764999`，绝不复用第 1 轮评测段）。本轮只执行**第 1 轮**，不自动启动第 2 轮或 B2/B3/B4/B5。

## 1. 科学动机与前置勘误披露（诚实机制归因）
- **Q11/Q12 勘误结论**：旧 `fixed_force_penalty` 权重（本研究称 **`CBF_old` / `Indep-DSRL`**）训练 wrapper 包在 `ActionChunkWrapper` 外层、每 4 步只读末次夹爪刚体 `cfrc_ext`、阈值 400N；真实训练日志显示 67/80 窗口严格 0 违例，13/80 窗口偶发 `-6.24` 至 **`-327.14`/chunk** 的极端平方尖峰（正常 chunk 任务奖励 `[-4,0]`），其 `config.yaml` 与 baseline 逐键相同。因此它不是受控力正则专家；本研究严禁使用“力正则专家”称呼它，只把它作为**独立 RL 盆地参照臂**。PG/PT 实测行为数据与预注册历史裁决不改判。
- **B1 科学问题**：若从 `baseline_240k` 暖启动、用**真正作用于螺母接触力 `oe_sum_pegenv`（内层逐 env step、有界不过量）**的力超额惩罚微调出受控新专家 `CBF_v2`（`ps=1`），那么在 `+10mm`、100-chunk 不早停、success 全程 OR 锁存协议下：
  - 到底是**单策略 `CBF_v2_t0`（从头全程跑新专家）**本身就相对 `baseline` 取得显著成功率增益且保护 easy（最简洁、审稿人最省事的 SOTA 路径）？
  - 还是单策略 `CBF_v2_t0` 未过主门时，**物理门路由 `Route_v2`**（复用 SG 冻结的 `PhaseStallGate` 常量把受阻无进展局切给 `CBF_v2`）能凭保 easy 与恢复互补过主门？
  - 用预注册**固定顺序层级检验（fixed-sequence，FWER α=0.05，免 Bonf）**让数据一次性裁决，不预设保路由或保单策略的意识形态。`CBF_old_t0` 同批作独立盆地参照，检验受控 `oe` 惩罚是否优于旧随机盆地+尖峰产物。

## 2. 预检标定（PREREG 冻结前、0 正式验证种子、0 CBF_v2 训练数据触碰）
- 预检脚本 `precheck_baseline_force.py` 在 **SG 跑完释放 GPU 后、PREREG 冻结前**运行：用 `ps=1` `baseline`（`CKPTS_BASE[1]`，sha256 在运行前核验）在 **0mm 标称环境**、专用训练段种子 **`760100–760147`（`PRECHECK_N=48`）** 上以与正式一致的初始化与 `predict_diffused(deterministic=False)` 跑满 400 步（无偏移），逐 env step 记录 `EnvForceExtractor.read()["oe_sum_pegenv"]`（4 位/6 位小数落盘精度见 `precheck_traces.json`）与 `ObservationWrapperRobomimic` 输出的 `r_task`（`raw_reward - 1`），以及 OR 锁存 `success`。这些种子属于训练段 `760000–760999`，与任何正式验证种子段（含 SG `763400–763599`、B1 `763600–763799`、sealed/dev）零重叠，只用于奖励超参安全标定。
- 预检对 `cv2_core.py` 中**已预先写死的两个候选惩罚配置**纯离线计算惩罚（不重复跑仿真）：
  - Config A：`F_TH=4.0, DELTA=4.0, BETA=0.04, PEN_CAP=0.6`（单 env step 惩罚 `pen = max(-PEN_CAP, -BETA*h(max(0,F-F_TH)))`，其中 `h(x)=x²/(2δ)`（`x≤δ`）否则 `x-δ/2`；单步绝对值严格 `≤0.6`）。
  - Config B：`F_TH=3.0, DELTA=4.0, BETA=0.06, PEN_CAP=0.8`。
- **预注册确定性选择规则**（`cv2_core.select_penalty_config`）：对每个配置计算：① 全体步触发率 `viol_rate = mean(F > F_TH)`；② 成功 episode 平均总惩罚绝对值与平均任务负奖励绝对值之比 `easy_pen_ratio`；③ 失败 episode 平均总惩罚绝对值 / 成功 episode 平均总惩罚绝对值 `fail_succ_pen_ratio`；④ 最大单步惩罚绝对值 `max_abs_step_pen`。通过条件（四条须同时满足）：`0.02 <= viol_rate <= 0.25`、`easy_pen_ratio <= 0.08`、`fail_succ_pen_ratio >= 3.0`、`max_abs_step_pen <= PEN_CAP + 1e-9`。**先选 A；A 不过才选 B；A、B 都不过则写 `selected_penalty=None` 并退出码 2，流水线拒绝启动正式训练，绝不盲目开训或事后手工改参。** 选择结果与全部候选统计写入 `b1_penalty_frozen.json`（append-only，拒绝覆盖）。
- **冻结时填入的预检选定结果**（预审后、正式冻结前由机械脚本替换并通过 `verify_freeze_ready.py` 核验，**代码文件 sha16 不变**）：
  - `b1_penalty_frozen.json` 的 sha256 前 16：**`4420ae0cf04a56d4`**
  - 选定惩罚参数行：**`F_TH=4.0, DELTA=4.0, BETA=0.04, PEN_CAP=0.6`**（格式严格为 `F_TH=<值>, DELTA=<值>, BETA=<值>, PEN_CAP=<值>`，与 `train_cbf_v2_warm.py` 内嵌字符串断言一致）。

## 3. 正式种子、环境、共享底座与训练协议
- **正式评测种子段**：全新零暴露 **`763600–763799`（`B1_N=200`）**，`offset_dx=+0.01`（+10mm），`SALT="v2_dev_eval_v1"`。开写代码前已全库扫描 `.jsonl` 的 `ep_seed`/`seed` 字段 0 重叠；`assert_b1_eval_seed` 硬拒绝 `[79500,79599]`、`[81000,81199]` 与段外种子。因本轮只训练 `ps=1` 的 `CBF_v2`，**全部 200 局正式评测固定 `policy_seed=B1_PS=1`**（`expected_b1_ps` 强制返回 1），保证评测的 `models_base[1]`、`CBF_v2(ps1)`、`CBF_old[1]` 底座权重与训练种子严格一致。跨 `ps` 分层泛化留到 B3 5-seed 全族阶段检验（本 PREREG 明确披露 B1 不做跨 ps 推断）。
- **底座**：`base_policy` 为 `cfg.base_policy_path` 加载的同一冻结扩散模型实例；`models_base[ps]`、`models_cbf_old` 与新模型 `model_cbf_v2` 均经 `DSRL.load(..., custom_objects={"diffusion_policy": base_policy})` 加载并断言 `diffusion_policy is base_policy`（三者共享同一底座）。新模型 checkpoint 来自暖启动训练 `b1_train_done.json` 记录的路径与 `sha256`（评测与分析均复核 sha 未变）。`b1_meta.json` 记录 `CKPTS_BASE` 与 `fixed_force_penalty` 各权重完整 sha256、底座 sha256、PREREG mtime epoch 与所有代码 sha16。
- **新专家训练环境包装（严格顺序）**：`make_robomimic_env` → `ObservationWrapperRobomimic`（旧 4 元组协议）→ **`OEForcePenaltyWrapper`（内层，继承 `gymnasium.Env` 但直接返回 4 元组 `(obs, reward+pen, done, info)`，`reset` 透传）** → `ActionChunkWrapper`（内层循环连调 4 次单步 `step`，把 4 个带罚 reward 相加后返回 5 元组给 SB3 `SubprocVecEnv`/`Monitor`）。外层 VecEnv 用与旧训练一致的 `make_vec_env(..., vec_env_cls=SubprocVecEnv)` 创建。单测验证 `OEForcePenaltyWrapper` 4 元组接口、单步惩罚精确值、4 步累加、`info` 字段与非零 `[OE_CBF]` 窗口日志。
- **暖启动与预填（规避 `resume_dsrl_cbf.py`/`utils.collect_rollouts` 已知缺陷）**：
  - 用 `DSRL.load(CKPTS_BASE[1], env=env, device="cuda", custom_objects={"diffusion_policy": base_policy})` 加载（实测 `policy.pth` 含 `actor.*` 与 `critic.*`/`critic_target.*`；`critic_noise` 与 actor/critic 优化器一并恢复），随后**重置 Adam 优化器**（`actor.optimizer` 用 `actor_lr`、其余用 `critic_lr`，消除旧 Adam 二阶矩状态对新奖励的不匹配），`model.learning_starts = 0`（确保 `_sample_action` 永不落入均匀随机动作分支）。
  - 预填：手动初始化 `model._last_obs = env.reset()` 等上下文后，循环调用 **`model._sample_action(learning_starts=0, action_noise=None, n_envs=env.num_envs)`**（与 `dsrl.py` 原生去噪和 `buffer_action` 完全一致）+ `env.step` + `model.num_timesteps += env.num_envs` + **`model._store_transition`**（由 SB3 原生正确处理 `done`/`terminal_observation`），预填 `n_prefill_sb3=10000` 个 `num_timesteps`（4 envs 下 2500 vec steps）。不使用 `utils.collect_rollouts`、不调用 `final_offline_step()`。
  - **critic-only burn-in**：`run_critic_only_burnin` 在 `try/finally` 中临时将 `actor.optimizer.step` 与 `ent_coef_optimizer.step` 替换为空操作并令 actor `requires_grad=False`，调用原生 `model.train(gradient_steps=burnin_grad_steps, batch_size=batch_size)`（burn-in 阶段 `lr_schedule` 指向 `critic_lr`）；`finally` 恢复原始 `.step` 绑定与 `requires_grad=True`。函数内置硬断言：**actor 权重前后逐张量 `torch.equal` 完全不变、critic 权重确实发生变化**（不满足立即抛错中止训练）。单测已用真实 Adam 对象覆盖正常与异常恢复路径。
  - **联合微调**：恢复 `step`，设常数 `lr_schedule` 为 `actor_lr`（覆盖 `_update_learning_rate` 保持一致），`model.learn(total_timesteps=n_additional_sb3, callback=cb, reset_num_timesteps=False)`（传增量步数，`reset_num_timesteps=False` 只续接 `num_timesteps` 而不清零；`_setup_learn` 将目标设为当前 `num_timesteps + n_additional_sb3`，避免 `resume_dsrl_cbf.py` 目标叠加歧义）。训练过程只用一个无 eval 开销的 `ProgressPrinter` 回调打印步数进度（不额外跑验证 rollout 占 GPU 预算）。结束后保存 `ft_policy_final.zip`，原子改名 `formal_train_ps1_tmp` → `formal_train_ps1`，原子写 `b1_train_done.json`（含最终 ckpt sha256 与完整训练摘要）。
- **训练超参与并行环境锁定（修复预审 Blocker 2：磁盘 `dsrl_square.yaml` 默认 `env.n_envs=1`，旧训练靠 CLI `env.n_envs=4` 覆盖）**：`cv2_core.TRAIN_HYPER` 显式锁定 **`n_envs=4`**，正式 `make_vec_env_fn` 直接使用 `int(TRAIN_HYPER["n_envs"])`（硬断言 `==4`），不读 yaml 默认 `n_envs`。精确字符串（正式自锁断言核对项）：`n_prefill_sb3=10000`、`burnin_grad_steps=1500`、`n_additional_sb3=25000`、`actor_lr=0.0001`、`critic_lr=0.0003`、`batch_size=256`、`n_envs=4`（`utd=20`、`train_freq=1`、`ent_coef="auto"` 沿用加载模型配置）。`n_envs=4` 下 `n_additional_sb3=25000` 对应 6250 次 `train()` 调用 × 20 梯度步（与旧 240k 训练 `_n_updates≈1.2M` 的换算关系完全一致）。
- **logger 与 tensorboard 隔离（修复预审 Blocker 1 / Major 1）**：`DSRL.load(..., tensorboard_log=None)` 加载并在 `execute_training` 开头显式 `model.tensorboard_log = None` 且 `model.set_logger(configure_logger(model.verbose, None, "SAC", reset_num_timesteps=False))`，确保 burn-in 阶段 `model.train()` 使用的 `model.logger` 已初始化（`DSRL.load` 本身不恢复 `_logger`），且全程不向原 baseline ckpt 目录写入任何 tensorboard 事件。`ProgressPrinter` 增加 `_on_training_start` 初始化 `_last_print=self.num_timesteps`，避免首步立即误打印。`eval` 与 `analyze` 的 `cur_map` 均额外重算并核对 `run_sh` 的 sha16；`eval` 续跑读盘亦断言 `new_cbf_ckpt_sha16` 与 `b1_train_done.json` 一致。
- **训练确定性设置**：`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.deterministic=True`、`benchmark=False`、`torch.use_deterministic_algorithms(True)`（GPU 冒烟会真实执行这些开关下的全流程，若不受支持会在 0 正式数据冒烟阶段暴露）。正式训练不做中途 ckpt 断点续训（~3.3h 单段一次跑完并原子落盘）；正式评测支持逐 seed 原子 fsync 断点续跑。

## 4. 正式 4 臂与 Route_v2 门（100 chunks = 400 env steps 不早停）
通用循环同 SG/PG：无 `break`/`continue`；动作 `predict_diffused(obs_b, deterministic=False)`，`ACT=4` 步直接 `env.step(a_raw)`（无 adm15）；`success` 为全程 `info["is_success"]` OR 锁存；`oe_fti = Σ oe_sum_pegenv*DT`（全 400 步）、`oe_ms_peak` 全 400 步最大。`chunks_log` 格式 `[ci, round(z,6), round(disp_mm,4), round(f_mean,4), succeeded_bool]`。每臂开头 `EpisodeRNGSync.seed_all_for_episode(env, 1, ep_seed, SALT)`，然后 `qpos[NUT_ADR=9] += 0.01`、`sim.forward()`、`env.step(np.zeros(7))[0]`。

1. `baseline`：`model_base`（`CKPTS_BASE[1]`）全程；`switched=None, switch_ci=None, n_cbf_chunks=0`。
2. `CBF_v2_t0`（**固定顺序第 1 候选，单策略从头跑新专家**）：全程 `model_cbf_v2`（`new`）；记录 `switched=None, switch_ci=None, n_cbf_chunks=100`。
3. `Route_v2`（**固定顺序第 2 候选，物理门路由到 `CBF_v2`**）：前段 `model_base`，在每 chunk 动作生成前调用 `update_switched` 判定并锁存；切后全部用 `model_cbf_v2`。触发条件与 SG 冻结 `PhaseStallGate` **逐字相同**：`ci>=20` 且最近 `8` 个已完成 chunk 平均 `f_mean`（下标 3）`>=2.0` 且 `eef_z`（下标 1）极差 `max-min <=0.015`（单位 m），**无超时兜底、绝不读 `succeeded`/`is_success`**。`switch_ci` 为首次切给新 CBF 的 chunk 索引（未切换为 `None`），`n_cbf_chunks = 100 - switch_ci`（未切换为 0）。
4. `CBF_old_t0`（非候选盆地参照臂）：全程旧 `fixed_force_penalty_seed1`（`old`）；`switched=None, switch_ci=None, n_cbf_chunks=100`。

`check_row_integrity`（正式每行写盘前、续跑读盘时、冒烟都执行）断言：所有臂 400 步/100 chunks/`nan_free`/有限 FTI/MS；三个非切换臂 `switched=None, switch_ci=None` 且 `n_cbf_chunks` 符合定义；`Route_v2` 未切换时 `traj_payload`（排除 `arm`/`switched`/`ckpt_role`）与 baseline 完全相等，已切换时 `0<=switch_ci<100`、`n_cbf_chunks==100-switch_ci` 且 `chunks[:switch_ci]` 与 baseline 逐元素相等。

## 5. 预注册统计分析与固定顺序主门（先写死后跑数）
- **分析前置硬检查**（`analyze_cbf_v2_b1.py`）：200 行齐全、seed 集合恰为 `763600–763799`、`policy_seed==1`、行 `script_sha256_16`/`new_cbf_ckpt_sha16` 与 meta/train_done 一致、实际加载 ckpt 文件 sha256 与 `b1_train_done.json` 一致、PREREG mtime 与 `b1_meta.json` 差 `<1e-3`、eval/core/wrapper/analyze/train 五个当前 sha16 与 `b1_meta.json` 完全一致（`train`/`analyze` 互锁）、`Route_v2` 离线从 `chunks` 因果复算 `switch_ci` 100% 一致、`I=0`/切换前违例 0。任一不满足直接报错退出，不写 `b1_analysis.json`。
- **Bootstrap**：`B=10000`，主索引 `idx` 由 `np.random.default_rng(20261229)` 生成 `(10000,200)` 全指标共享；easy 子集索引 `easy_idx` 由 `np.random.default_rng(20261230)` 在固定观测 `baseline-easy` 集合上生成 `(10000,max(n_easy,1))`。全部主门 CI 用普通 **95% CI（2.5%,97.5%）**。
- **固定顺序层级检验（2 个预指定候选、FWER α=0.05、免 Bonferroni 的数学依据）**：按 Holm 固定顺序（serial gatekeeping）理论，对有序候选序列逐个检验，**只有前一个候选的原假设被拒绝才检验下一个候选**，则整条链的家族错误率 FWER 严格 `≤ α=0.05`，每步检验无需 Bonferroni 折半。代码通过 `tested_in_sequence` 参数机械实现该约束：一旦 `CBF_v2_t0` `pass_primary_pareto=True`，`Route_v2` 的 `tested_in_fixed_sequence=False` 且其所有确证门标志强制 `False`（只保留描述性 CI 数值展示）。
- **候选 1 `CBF_v2_t0` 主门**（Step2 仅在 Step1 通过时计入层级，代码同时算 `step1 & step2` 布尔等价层级路径）：
  - Step1 `step1_succ_vs_base`：`d_succ(CBF_v2_t0 − baseline)` 95% CI 下界严格 `>0`；
  - Step2 `step2_easy_pass`：`easy_ret` 点值 `>=0.94`（`easy_ret` = baseline-easy 中候选成功的比例；`n_easy==0` 时记 0.0 必不过）。
- **候选 2 `Route_v2` 主门**（仅在 `CBF_v2_t0` 未过时进入确证检验）：
  - Step1：`d_succ(Route_v2 − baseline)` 95% CI 下界严格 `>0`；
  - Step2：`easy_ret >= 0.94` **且** `d_easy(Route_v2 − CBF_v2_t0)`（在观测 baseline-easy 子集上用 `easy_idx` 重采样的配对均值 95% CI）下界严格 `>0`。这样若路由胜，它证明了“比从头跑新专家更好地保住 easy 且同时相对 baseline 显著涨成功率”。
- **次级参考指标（不改判主门）**：`fti_sig_vs_base`（`d_fti` 95% CI 上界 `<0`）、`ms_ni_ok_vs_base`（`d_ms` 95% CI 上界 `<0.5N`）、`hard_rec`（含 Wilson95）、切换率/中位切换 ci/`unswitched_n`/`easy_strict_i0_protected_frac`、`CBF_v2_t0 − baseline` 与 `CBF_old_t0 − baseline` 的描述性 Δsucc/ΔFTI CI。明确披露 `policy_seed_note`（B1 全固定 ps=1，跨 ps 留 B3）。
- **裁决汇总 `w_key`（互斥穷尽）与 `winner`/`scale_to_5seed_recommended`**：
  1. `CBF_v2_t0` 过主门 → `winner="CBF_v2_t0"`，`w_key="single_cbf_v2_pareto_pass"`；
  2. 否则 `Route_v2` 过主门 → `winner="Route_v2"`，`w_key="route_v2_pareto_after_single_fails"`；
  3. 否则若两候选任一 `easy_ret>=0.94` → `winner=None`，`w_key="easy_protection_only_no_sig_succ_gain"`；
  4. 否则 → `winner=None`，`w_key="none_pass_b1"`。
  - `scale_to_5seed_recommended = (winner is not None)` 只是内部建议标志；`auto_run_new_sim=False`，绝不自动启动第 2 轮或 B2/B3/B4/B5，也绝不自动碰 dev/sealed。B2/B3 启动须另立 B3 PREREG、过 Gemini 预审并确认预算。
- **7 个强制元字段**同时写入 `b1_analysis.json` 顶层与 `B1_REPORT.md` §0 表：`study_type`、`seed_segment`、`dev_exposure_count`、`determinism_mode`、`code_and_ckpt_sha256_16`、`metric_scope`、`falsification_rule`。

## 6. 本地预检、GPU 冒烟与防改/续跑守卫
- **本地纯 CPU 预检（已完成/冻结前必重跑）**：`py_compile` 全部 `.py`；`test_cv2_unit.py` 打印 `ALL CV2 B1 UNIT TESTS PASS (4/4 groups)`（4 组：种子守卫与常数；Huber 精确值/封顶与内层 4 元组 wrapper 的 4 步累加及日志；Route 门边界/因果第 5 列无关/锁存/override 隔离/model_kind；候选主门边界与预检 A/B 优先/回退/全失败选择规则）。`analyze_cbf_v2_b1.py --self-test` 打印 `B1 ANALYZE SELF-TEST PASS` 且末尾 `return`。另已独立用真实 `torch.optim.Adam` 参数测过 `run_critic_only_burnin`（正常与异常路径 `requires_grad`/step 恢复、actor 不变 critic 变）并在 `/tmp` 临时目录用合成 200 行完整运行未改动分析主函数覆盖**全部 4 个 `w_key` 分支**（本次预检曾抓到并修复一处 `b_ms` 漏定义的 `NameError`——若只做 `--self-test` 会漏掉）。正式开跑前 `run_b1_formal.sh` 会再次运行 `{ $PY test_cv2_unit.py && $PY analyze_cbf_v2_b1.py --self-test; }`。
- **GPU 冒烟（在 PREREG 冻结前运行，全部写 `smoke_*` 文件，0 正式数据）**：
  1. 训练冒烟：`$PY train_cbf_v2_warm.py --smoke`（使用固定测试惩罚 Config A 值，与正式 `b1_penalty_frozen.json` 无关；2 envs、小步数 `prefill_vec=8`、`burnin_grad_steps=8`、`n_additional_sb3=24`），完整走预填→critic-only burn-in（断言 actor 不变 critic 变）→联合 learn（断言 actor 变）→保存重载 ckpt 并 `predict_diffused` 推理验证输出形状 `(2,28)` 有限，打印 `B1_TRAIN_SMOKE_PASS` 并写 `smoke_train_summary.json`。
  2. 评测冒烟：`$PY eval_cbf_v2_b1.py --smoke` 加载上述冒烟训练产出模型与 `CKPTS_BASE[1]`、旧 CBF ckpt（共享同一 `base_policy` 并断言 `is` 同一），在 `(760001,1)`、`(760900,1)` 上跑正常 4 臂并 `check_row_integrity`；另跑 `disable_switch` 与 `force_trigger_ci=5` 验证 `Route_v2` 非空未切换 I=0 与强制 ci=5 切换路径；单臂重跑 `Route_v2`/`CBF_v2_t0` 断言逐字段相等；打印 `B1_SMOKE_PASS (...)`。
- **正式防改守卫**：
  - 训练正式拒绝条件：`CUBLAS_WORKSPACE_CONFIG` 非 `:4096:8`、`PREREG_CBF_V2_B1.md` 不存在、`b1_analysis.json` 已存在、`b1_train_done.json` 已存在、`b1_penalty_frozen.json` 非 PASS 或缺 `selected_penalty`。首次正式原子写 `b1_meta.json`（锁定 PREREG mtime、7 个文件 sha16（含训练/评测/分析/core/wrapper/`run_b1_formal.sh`）与 `b1_penalty_frozen.json` sha16、惩罚值与 `TRAIN_HYPER`、种子范围、各 ckpt 完整 sha256）。训练脚本还会检查 PREREG 文本包含全部上述 sha16、精确惩罚参数 `k=v` 字符串与 `TRAIN_HYPER` 字符串（`run_sh` 的 sha16 也在 PREREG 表内核对——**注：运行 `run_b1_formal.sh` 时不能自改 `run_b1_formal.sh`，否则训练子进程内 sha16 计算不一致；脚本本身运行中不改文件，sha 稳定**）。
  - 训练在临时目录 `formal_train_ps1_tmp` 完成后原子改名 `formal_train_ps1`（拒绝覆盖已存在目录），写原子 `b1_train_done.json`。
  - 评测正式守卫：`CUBLAS_WORKSPACE_CONFIG` 正确、PREREG/`b1_meta.json`/`b1_train_done.json` 存在、`b1_analysis.json` 不存在、PREREG mtime 与代码 sha 全部与 meta 一致、所加载新 ckpt sha 与 `b1_train_done.json` 一致。逐 seed 4 臂跑完通过 `check_row_integrity` 后一次性 append + `flush` + `os.fsync`；中断后重跑 `run_b1_formal.sh` 会跳过训练（因 `b1_train_done.json` 已存在且做完整哈希校验），评测按 `done` 种子跳过已完成行续跑；分析完成后 `run_b1_formal.sh` 顶部拒绝重复运行。

## 7. 冻结文件 sha256 前16 表（预审后若代码改动则重算更新并复核）
| 文件 | sha256 前16 |
|---|---|
| `cv2_core.py` | `dc64fb6b67763682` |
| `oe_penalty_wrapper.py` | `d2007e8bbd1bc022` |
| `train_cbf_v2_warm.py` | `15879218b4806c0a` |
| `eval_cbf_v2_b1.py` | `9db3d5374befe673` |
| `analyze_cbf_v2_b1.py` | `fcee8ee3701bbce8` |
| `test_cv2_unit.py` | `45a38c8b2067b71a` |
| `run_b1_formal.sh` | `a7d2cdffaada2603` |
| `precheck_baseline_force.py` | `cba74433b9de5eb3` |
| `verify_freeze_ready.py` | `f6bc8e22f21f7ef4` |

注：`train_cbf_v2_warm.py` 运行时 `locked_sha16_map` 含 6 个键 `train/eval/analyze/core/wrapper/run_sh`（均直接以 sha16 字符串出现在上表）加 `penalty_json_sha16`（替换后的 `4420ae0cf04a56d4` 原值即满足其 `f"`{v}`"` 断言）；`verify_freeze_ready.py` 额外核对全部 9 个文件的 sha16 表格逐行匹配。底座与 ckpt 同 SG/PT 冻结清单（底座 sha16 `e4b391aedc33e8a9`）。

# 顶刊 SOTA 路线紧急独立会诊简报（2026-12-27 下午，内嵌已核实数字与今日新取证）

> 背景与目标：用户（项目负责人）只追求**顶刊级 SOTA / 强正向方法结果**，实现细节由我们自主拍板，不需要“向导师汇报/请示细节”路线。导师原 G1–G4 仅保留 G4（冻结共享 `base_policy` 扩散底座）与诚实预注册纪律；论文不得写旧 G1/G2/G3 内部代号。
> 硬红线：绝不伪造数据、绝不事后改旧 PREREG 门冒充 PASS（旧负结果永久归档）、绝不触碰 dev `79500–79599`（已暴露 9 次且 n=100 功效不足，退役）、绝不擅自启封 sealed `81000–81199`（启封须用户当场单独批准，且方法 100% 冻结）。所有新验证只用全新零重叠种子段（全库 `.jsonl` `ep_seed` 查重 + 硬守卫）。新代码正式开跑前必须过 Gemini 氢代码预审（`PASS_TO_FREEZE`）。
> 算力约束：**单卡 NVIDIA V100-32GB，所有 GPU 任务严格串行**；容器不定时外部重启可能打断（需逐 seed fsync + 断点续跑，但不按固定钟点提前停机）。

## 1. 当前在跑的冻结实验（请勿建议改动它，它已冻结且正在运行）
- **SG（Sparse Phase-Stall Gate）**：目录 `v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/`，`PREREG_SG.md`（sha16 `bc4da5fa77dc2943`，chmod 444，mtime `1798347596.634804242`）。
- 种子 `763400–763599`（n=200，ps 各 40，`+10mm`，100-chunk 400 步不早停、success 全程 OR 锁存、无 adm15、raw `predict_diffused(deterministic=False)`）。13:13 进入 FORMAL，预计 **18:10 左右**跑完并自动分析（约 5h GPU）。
- 4 臂：`baseline`、`CBF_t0`、`PhaseStallGate`（**唯一确证候选**）、`Timer20`（非确证描述性定时参照，ci=20 无条件切 CBF）。
- `PhaseStallGate` 规则：`ci>=20` 且最近 8 个已完成 chunk 平均 `f_mean`（`oe_sum_pegenv` 的 4 步均值，N）`>=2.0` 且窗口内 `eef_z`（m）极差 `max-min <= 0.015`，锁存切 CBF（`models_cbf`），**无超时兜底，不读 `is_success`**。离线旧批触发回放切换率约 0.27（PG 段）、0.30（CB10 段）、0.344（CB15 段）。
- 主门 `pass_primary_pareto`：`M=1` fixed-sequence（FWER α=0.05，每步普通 95% CI，B=10000）：Step1 `Δsucc(PSG−baseline)` 95% CI 下界>0；Step2（仅 Step1 过后测）在观测 baseline-easy 子集上 `d_easy(PSG−CBF_t0)` 95% CI 下界>0 且 `easy_ret>=0.94`。

## 2. 历史已收官实验精确数字（全部预注册，非 dev、非 sealed）
### 2.1 PT（`progress_timeout_pilot/`，`763000–763199` n=200，+10mm 不早停，12-26 收官）
- 4 臂：`baseline` / `adm15` / `V1`（ci>=20 切 CBF，但代码 `switched = not succeeded`）/ `V4`。
- base succ **0.7550**（easy=151/hard=49），adm15 succ **0.7350**（easy_ret 0.9338、hard_rec 0.1224）。
- `V1`：succ **0.8050**（Δ+0.050，普通 95%CI [0.005,0.100]，**Bonf M=2 97.5% CI [-0.005,0.110]**），hard_rec **0.3469**（17/49）、easy_ret **0.9536**（7/151 easy 丢失），FTI 34.75（d_FTI=-2.99，95%CI [-17.84,12.94]），MS d=+0.18。K=20 前 0/200 局成功，切换率 **200/200（100%）**。本地用配对 bootstrap 复核 `V1` 的 Bonf M=2 区间正是 `[-0.005,0.11]`（上节数字用脚本输出为 `[-0.0050,0.1100]`，Bonf97.5 为 `[-0.005,0.11]`，无矛盾）。
- `V4`：succ 0.810（Δ+0.055），Bonf M=2 97.5% CI `[0.0,0.115]`（下界恰 0.0）。历史裁决归档 `g12_full_pass_g3_fail`。

### 2.2 PG（`phase_gate_pilot/`，`763200–763399` n=200，+10mm 不早停，今天 05:20 收官，预注册主裁决 `easy_protection_only_no_sig_succ_gain`）
- 4 臂（100-chunk 不早停）实测：

| 臂 | succ | d_succ 普通95%CI / Bonf97.5 | easy_ret | hard_rec | FTI | MS_peak | 切换率 / 切换中位 ci |
|---|---|---|---|---|---|---|---|
| baseline | 0.7550 | — | 1.000 | 0.000 | 41.61 | 8.687 | — |
| CBF_t0 | 0.7250 | [-0.105,0.045] / [-0.115,0.06] | 0.7815 | 0.551 | 31.49 | 8.321 | — |
| ContactGate | 0.7400 | [-0.065,0.035] / [-0.07,0.04] | 0.9073 | 0.2245 | 34.54 | 9.448 | 0.96 / 16 |
| StallGate | 0.7850 | [0.005,0.06] / [0.0,0.065] | 0.9934 | 0.1429 | 30.44 | 9.126 | 1.00 / 50 |

- ContactGate：ci>=8 且近 2 chunk 平均 `f_mean>=0.8N` 触发（无兜底）；`unswitched_n=8`。
- StallGate：`ci>=50` 兜底或 `ci>=20` 且近 3 chunk 平均 `f_mean>=2.0N` 且平均 `disp_mm<0.5` 触发；170/200（85%）走 ci=50 兜底，`unswitched_n=0`。
- 事后纯 CPU 拆解（**非预注册确证，仅探索性**）：
  - 逐局 2×2：base&CBF 都成功 118、仅 base 成功 33、仅 CBF_t0 成功 27、都失败 **22**。理想逐局二选一上限 = **0.89**（相对 base +13.5pp 理论空间）。
  - 按 StallGate 切换时刻分组（同组 CBF_t0 作参照）：
    - `ci∈[25,40)` 触发组 n=19（其中 base-hard 17 个）：cand hard 救回 **5/17**、easy 损失 **0/2**；同组 **CBF_t0** 能救 **13/17** hard。
    - `ci==50` 兜底组 n=170（base 成功 146，base-hard 24 个）：cand 在剩余 24 个 base-hard 上只救回 **2/24**，而 **CBF_t0** 在这同样 24 局上救回 **12/24**；easy 损失 **1/146**（仅 1 个在 fsc>=50 的 easy 受损）。
  - `CBF_t0` 的 `first_succ_chunk` 分布（含全部局）：<20 的 hard 恢复 0/49，<30 的 9/49，<40 的 18/49，<50 的 22/49，<60 的 24/49（总 CBF_t0 成功 145 局/200=0.725，CBF_t0 在 base-hard 上总恢复 27/49）。
  - `baseline` chunk 力 `f_mean` 分位数（PG 200 局落盘值）：全体 chunk p10/25/50/75/90/95/99 = **0.0 / 0.155 / 0.155 / 0.155 / 2.885 / 14.54 / 40.804 N**（**75% 的 chunk 几乎零接触力**，呈强零膨胀+重尾）；hard 局 chunk 10..44 分位数 = **0 / 0.155 / 0.155 / 6.611 / 25.645 / 37.571 / 67.098 N**（hard 是间歇暴力脉冲+无接触游荡混合）；easy 局 chunk 10..24 = 0 / 0 / 0 / 0.155 / 2.142 / 6.332 / 17.819 N。
  - `baseline` 局级 `oe_fti` 分位数 p10..p99 = **3.606 / 4.832 / 8.13 / 19.966 / 107.956 / 228.611 / 431.703**。

### 2.3 其它历史证据（同批口径注意）
- 两轮学习的 `p_fail` 分类器门（`handoff_feas_pilot` n=120 与 `handoff_recgate_pilot` n=150）全部预注册 `none_pass`；`p_fail` 预测“baseline 失败”但预测不了“CBF 能救”（pilot1 与 CBF 接管成败 Spearman -0.408，pilot2 相关 -0.076）。
- `cbff_system_compare`（+10mm n=250，`761600–761849`）与 `cbff_p15`（+15mm n=250，`762000–762249`）**含成功早停**（`if succeeded: break`），所以其 `System-CBF` FTI=28.51 vs base 61.98 不能与 PT/PG 不早停 FTI 直接比大小；早停协议下 CBF 在 +10mm succ 0.760 vs base 0.668（easy_ret 0.838），在 +15mm succ 0.700 vs base 0.628（Bonf CI 跨 0，easy_ret 0.764）。`12-02` 0mm 无偏移不早停重评（seed 50000–50199）native succ：baseline 0.781±0.058 vs CBF/ffp 0.829±0.010（5 seed 描述均值；注意是旧协议 native success）。
- 旧 GateSearch / 导纳安全线：多次显著降 FTI/力率且保 easy（0.96–1.0），但 hard 恢复弱。M2 全程 steer 毁 easy、M3 W2b 蒸馏≈随机、Step4 fix1 μ 训练后与基线 0 差异、Stage 1b 随机潜搜索硬止损——**冻结先验潜空间点均值 μ 和在线潜搜索冲解卡路线已永久止损**。

## 3. 【今天 13:50 新取证，最高优先级】“CBF 专家”其实是惩罚几乎零激活的另一条 RL 训练轨迹！
我们刚刚本地核查代码、配置文件、tensorboard 与真实训练 stdout 日志（全部可在本工作区复核，相关路径见 §7），发现**此前把 `fixed_force_penalty` 权重称为“力正则/力惩罚 CBF 专家”的机制解释不成立**：

1. **代码与配置差异只有 wrapper 本身**：
   - `diff -w train_dsrl.py train_dsrl_cbf.py`：除缩进外**只多两行**——`from cbf_reward_wrapper import CBFRewardWrapper` 和 `env = CBFRewardWrapper(env, f_max=400.0, alpha=0.001)`。
   - 5 对 `CKPTS_BASE[ps]` 与 `fixed_force_penalty_seed{ps}` 的 `.hydra/config.yaml` **逐键 diff 为空 `{}`**（完全相同：`seed=ps`（1..5）、`utd=20`、`actor_lr=0.0003`、`ent_coef=-1` 自动熵调节、`discount=0.999`、`train_freq=1`、`init_rollout_steps=2001`、`n_envs=4`、`act_steps=4`、同一 `dsrl_square.yaml`、同一 `state_3000.pt` 扩散底座）。训练脚本**未开 `cudnn.deterministic` / `use_deterministic_algorithms`**。
2. **wrapper 本身的物理与粒度缺陷**（`cbf_reward_wrapper.py`）：
   - 它包在 `ActionChunkWrapper` **外层**（`ActionChunkWrapper` 内部连跑 4 个 env step 并累加 reward、合并 `is_success`），所以 wrapper **每 4 env steps（1 个 chunk）只被调用一次 `step`**，只在 chunk 结束后的**最后 1 个 env step** 读一次力（前 3 步的力完全看不到也不进惩罚）。
   - 力读取方式是遍历 3 个**夹爪刚体** `['gripper0_eef','gripper0_rightfinger','gripper0_leftfinger']`，各取 `sim.data.cfrc_ext[bid][:3]` 的**绝对值分量累加**成 3 维向量，再取 L2 模长 `force_mag`。这与评测的 `oe_sum_pegenv` **完全不同对象**：`EnvForceExtractor` 的 `oe_sum_pegenv` 是 `SquareNut`（`geom_kind='obj'`）与孔板/其它几何（默认归 `'peg'`）及 `env` 接触的逐接触力范数之和（见 `src/steer_comply/force_sensor.py`）。
   - 仅当 `force_mag > f_max(=400)` 才罚 `reward += -0.001*(force_mag-400)^2`。`CBFRewardWrapper` 内部按各 worker 本地步数每 20000 步打印一次窗口统计，**4 个 `SubprocVecEnv` worker 各自打印**。
3. **真实训练日志铁证**（例如 `logs/cbf_seed2_20261122_2312.log`、`logs/cbf_seed5_20261130_1136.log` 等含 `[CBF] total_steps=` 的文件）：
   - 各窗口 `force_mean` 只有 **~1.58–4.83**，`force_max` 多在 **134.9–373.4**（偶见单个尖峰略超 400），**`violation_rate` 全部 ≤ 0.00015（大多数窗口 0.000000）**，**`penalty_mean = 0.000000`**（最多窗口 `total_violations` 为 0 或个位数 1）。即在 240,000 SB3 chunk 步训练中，**400N 惩罚的触发次数约为百万分之几到十万分之几十量级，对累计奖励梯度的贡献实质为 0**。
4. **两组权重为何差异巨大——其实是独立随机 RL 训练盆地差异**：
   - DSRL-NA 机制（`dsrl.py`）：冻结 `diffusion_policy` 是去噪器；`actor` 是随机初始化的 MLP 噪声策略，输出噪声向量（经 `scale_action/unscale_action`），再由 `diffusion_policy(obs, noise)` 去噪成环境动作 chunk。训练期 replay buffer 存的是**去噪后的环境动作**（`dsrl.py:451 buffer_action = action`），critic 是环境动作上的 Q，另有蒸馏 `critic_noise`。
   - tensorboard `rollout/success_rate`（0mm 训练 rollout）：`base1` 在 35.2k 步为 0.43、70k 步跌至 0.16、之后升到 0.88（约 350k 步处）；`cbf1` 同期从 0.57@25.6k → 0.76@76k → 0.91@252.8k；`base2` 0.22@34.4k → 0.83@340k，而 `cbf2` 0.64@34.4k → **0.97@340k**（明显早期收敛更快、曲线更高）。两组 seed 标称同为 `seed=1`/`seed=2`，但因 wrapper 不同、RL 训练非确定性与探索轨迹混沌分叉，最终落在**不同微调策略盆地**。
   - 另外 checkpoint zip 里 `policy.pth` 实测同时含 `actor.*`（16 键）和 `critic.*`（28 键），另有 `critic_noise.pth` 与 optimizer 文件；所以 `DSRL.load(ckpt, custom_objects={"diffusion_policy": base_policy})` 会恢复 actor+critic 权重与 `critic_noise`。
   - 已有续训脚本 `resume_dsrl_cbf.py`（只读过，本轮未跑）：用 `DSRL.load` 从旧 CBF ckpt 加载，然后手动 for 循环收集 `WARMUP_STEPS=10000` 步 `model.predict_diffused` 并直接 `model.replay_buffer.add(...)` + `final_offline_step()`，再 `model.learn(reset_num_timesteps=False)`。**我们怀疑这个手动 warmup 循环在 `done=True`（`SubprocVecEnv` 自动 reset）时把 `next_obs`（可能是自动 reset 后的新 episode 初始观测而非 terminal_observation）直接存进 buffer 且没有把 terminal 真值 obs 正确处理，请你读代码核实**。另外正式学习部分用官方 `utils.collect_rollouts` 还是 SB3 `_store_transition` 更稳妥，请给明确结论。
   - **本机现成 checkpoint 池盘点**：除 seed1 有较多中间步数 ckpt（32 个 step≥20k 的 ckpt，跨多个 run）外，seed 2/4/5 各只有 2 个（`240000` 的 baseline 版与 CBF 版各 1 个），seed3 仅 4 个（含 `160k/80k/240k`）。**不存在跨 5 个 ps 均匀齐整的“免费多步数 checkpoint 专家池”**（详见 `ckpt_pool_and_oe_force_summary.json`，已内嵌关键数字）。

## 4. 基于旧事实、尚未吸收第 3 节新取证拟出的两套候选路线（请重点批判/重构）

### 路线 A（假设 SG 过主门：现有权重对 + 冻结 PhaseStallGate 直接扩验，零训练）
- **A1 独立新段复验**：n=300（ps 各 60，新段如 `763600–763899`）4 臂（同 SG 4 臂与主门定义），预计 ~7.3h GPU。
- **A2 跨偏移泛化矩阵**：`0mm`、`+5mm`、`+15mm` 三个独立测试块，各 n=200 4 臂，共 ~14.7h GPU（计划写进一个 PREREG 的三个预注册测试块，多偏移门用 IUT 或各自写死）。
- **A3 Sealed 盲测**：`81000–81199` n=200 4 臂，~4.9h（用户批准启封后）。
- 合计约 **27 GPU 小时**。我们目前没解决的一个疑点：**0mm 上 `CBF` 权重本来就是 0mm 训的，0mm native 重评 CBF 甚至 0.829 > base 0.781**——如果照抄 SG 的 `pass_primary_pareto`（要求 PhaseStallGate 的 `easy_ret` 显著优于 `CBF_t0` 且 `easy_ret>=0.94`），在 0mm 上 Step2 可能天然不合理/不可能过，或者 `PhaseStallGate` 在 0mm 根本很少触发导致 Δsucc≡0 Step1 必挂。请给出跨偏移实验的正确预注册主指标/非劣边际/功效设计。

### 路线 B（若 SG 不过主门，或要更强的 SOTA 方法：训练真正对齐 `oe` 力的 `CBF-v2` 专家 + 路由）
- **B0**：纯 CPU 从历史数据标定 `oe` 力分布定新奖励；改造 `train_dsrl_cbf_v2.py` 支持暖启动加载 actor+critic+replay 预填（修正第 3 节 wrapper 粒度与刚体口径缺陷）；过 Gemini 氢预审。0 GPU 训练小时。
- **B1 1-seed 快筛（硬止损最多 2 轮）**：先训 1 个 `ps` 的 CBF-v2（原估 40k SB3 步 ≈ 4.5h，依据是实测旧训练每 20k SB3 步约 2.1h），在该 `ps` 专属新段跑 n=200 4 臂评测（原估 ~4.9h；须含 `CBF_v2_t0` 公平臂）。每轮约 9.4h，预留 2 轮约 18.8h。
- **B2 补齐其余 4 个 `ps` 训练**：冻结奖励后其余 4 个 `ps` 各 40k 步 ≈ 4×4.5 = 18h。
- **B3 全族独立确证（公平性 4 臂）**：n=300（ps 各 60）新段 4 臂：`baseline` / `CBF_v2_t0`（新专家从头全程跑）/ `Route`（门控路由）/ `Timer20`（或旧 CBF_t0），约 7.3h。核心逻辑：若新专家从头跑本身就很强，必须证明“路由比新专家从头跑更优”或在同等成功率下显著降力且 I=0 保护，否则单策略直接赢就不需要门控。
- **B4 跨偏移矩阵**：0/+5/+15mm 各 n=200 4 臂 ≈ 14.7h（计划 CBF-v2 只在 0mm 标称训，以免承担“同偏移单策略基线”的额外训练债——请评估这是否合理）。
- **B5 Sealed 盲测**：n=200 4 臂 ≈ 4.9h（用户批准启封后）。
- 合计约 **54–64 GPU 小时（2.5–3 天连续单卡）**。未含第 2 任务（第 2 任务 `can/lift/transport` 本机有 yaml 配置但无本地预训练扩散底座 `state_5000.pt` 和离线 npz，从零到 DSRL 估 8–10 天 GPU/任务，性价比存疑）。

## 5. 我们初步（未经验证）的机制归因假设——请严格检验有没有逻辑漏洞
1. 我们之前把 PG 的“冷交接折损”（同样 24 个 ci=50 未成功 hard 局，CBF_t0 救 12/24、StallGate 在 ci=50 切只救 2/24）解读为“baseline 前段把几何构型推深导致 CBF 难以接手”。请严格审视这里的混淆：① 这 24 局是按“baseline 在 50 chunk 内未成功”事后筛出的子集，`CBF_t0` 在这 50 chunk 内已经跑了自己的轨迹（不在同一状态上起跑）；② 切换后剩余时程只有 50 chunk，而 CBF 自己 0 局 hard 在 chunk<20 成功、大量 hard 在 21–50 才成功——切到 CBF 后 `first_succ_chunk` 的相对耗时分布能从落盘数据复算。请给出**仅用冻结 PG JSONL 就能做的零新仿真判别分析**（例如按切换后 CBF 首次成功所需 chunk 数分布、对照配对子集重加权等），以判断“状态/几何卡深”与“剩余时程不足/选择偏差”各占多少解释力。
2. 既然第 3 节证明 CBF 惩罚≈0，**“Phase-Dependent Steering Conflict（相位依赖 steering 冲突）”** 与 **“两个独立 RL 微调盆地的能力互补/策略多样性”** 哪个才是站得住的论文机制叙事？审稿人若发现我们的“force-regularized expert”根本没施加成力惩罚，会不会一票拒稿？我们必须在论文与 ledger 里怎样更正与补救（例如补做真正受控的“同起点+同缓冲+唯一奖励差=力惩罚”对照实验）？

### 5.1 补充本地零 GPU 检验（简报发出前刚算出的精确数字）
- 在 `ci=50` 组那 24 个 base-hard 中，`CBF_t0` 救回的 12 局的 `CBF_t0.first_succ_chunk` 具体值为 **`[23, 23, 25, 27, 30, 31, 32, 33, 34, 36, 50, 82]`**——**11/12 在 ≤50 chunk 内成功、10/12 在 ≤40 chunk 内成功**，而 `StallGate` 在 ci=50 切后同样给了 50 个 CBF chunk（50..99）却只在该组总共救回 **2/24**。
- `StallGate` 全部 7 个 hard 恢复案例的 `switch_ci` 为 `[31,34,36,38,39,50,50]`，切后所需 CBF chunk 数 `first_succ_chunk - switch_ci` 为 **`[3, 7, 13, 17, 26, 31, 49]`**。`ContactGate` 成功接管的案例中也多次出现在切后 **5–13 chunk** 内成功（如 sw=31 后 5、6 chunk 成功）。
- 这强烈削弱“剩余 50 chunk 时程不够”的解释，但**尚未排除“按 ci=50 仍未成功筛选”造成的选择偏差/两臂在 0..49 已积累的不同成功锁存与状态分布**（例如 CBF_t0 在该子集前 50 chunk 已成功的局若已锁存 success，请注意：这里的 12/24 在 CBF_t0 上的 `first_succ_chunk` 是 23..50，说明它们本来就是在 chunk 23–50 才成功的；而 StallGate 在 0..49 跑的是 baseline，一直到 50 都未成功）。请从因果推断角度严格拆解这一组对比到底说明了什么、还不能说明什么。

## 6. 请你输出哪些具体决策（要敢拍板、给可执行参数与止损线）
1. **总路线裁决与排序**：请对 A 路线、B 路线、以及你提出的更优路线（包括但不限于：先做真正受控的暖启动力惩罚专家；用 checkpoint/盆地多样性做多策略路由；直接放弃双专家路由改推单一新专家 SOTA；多偏移矩阵优先级 vs 第 2 任务等）按“顶刊审稿说服力提升 / 每 GPU 小时”排序，给出**单一主推主路线**（含明确触发条件：若 SG PASS 怎么走，若 SG FAIL 怎么走，若 A 某步 FAIL 怎么熔断）。
2. **奖励与训练设计具体方案**（若你建议训新专家）：力度量用哪个（`oe_sum_pegenv` 每 env step 积分 vs `cfrc_ext` vs 动作范数/力率）？wrapper 应放在 `ActionChunkWrapper` 内层还是逐 env step 钩子（保证 4 步都罚、惩罚量纲与 4 步累加 reward 匹配）？从现有 `oe` 零膨胀重尾分布（给定量位数）出发，建议的惩罚形式（平方超额、hinge、Huber、对数）与阈值/权重初值范围、如何先花 10 分钟用仿真或旧数据验证惩罚非零且不过量（避免又训出一个 penalty≈0 或 penalty 爆掉毁 easy 的权重）？暖启动 critic/actor 加载与 replay 预填的正确代码模式（结合 `resume_dsrl_cbf.py` 缺陷给出正确伪代码或明确改法）、LR/ent_coef/KL 锚定、步数预算与快速判据。
3. **公平对照臂清单**：每个候选阶段必须配哪几个臂（4 臂上限内如何取舍：`baseline`、`CBF_old_t0`、`CBF_v2_t0`、`Timer20`、路由臂如何取舍，是否拆成两组嵌套对照），以避免审稿人质疑“不公平基线”或“单策略从头跑更强”。
4. **统计门与样本量建议**：给定当前已知的 `d_succ`、discordant pair 数（如 PT V1 为 24 对 discordant：`+17/-7`、PG StallGate 更少），n=200 与 n=300 在 95% CI 下界>0 与主门功效上的现实把握有多大？跨偏移各块主门如何设（尤其 0mm 块与 +5/+15mm 块非对称门设计）？sealed n=200 够不够当最终盲测主表？多重性怎么处理才干净？
5. **现在就做（SG 18:10 跑完前还有约 4 小时 GPU 占用，但 CPU 完全空闲）**：哪些纯 CPU 工作（离线力标定、冻结局重分析、代码编写+单测+Gemini 预审预备，**不触碰 SG 正式数据调参、不占用 GPU**）值得立即并行完成？请给出精确工作清单与优先级，尽量缩短 SG 结束后的 GPU 切换空档。

## 7. 工作区可读关键文件（cwd 在 `/data/coding/dsrl`，全部可读，严禁修改）
- 训练与奖励源码：`/data/coding/dsrl/train_dsrl.py`、`train_dsrl_cbf.py`、`cbf_reward_wrapper.py`、`resume_dsrl_cbf.py`、`env_utils.py`（`ActionChunkWrapper`）、`utils.py`（`collect_rollouts`、`load_base_policy`、`LoggingCallback`）。
- DSRL 实现：`/data/coding/dsrl/stable-baselines3/stable_baselines3/dsrl/dsrl.py`（重点 `predict_diffused`、`_sample_action`/`predict`、`train`、`_get_torch_save_params`、父类 `_store_transition`）。
- 力提取：`/data/coding/dsrl/src/steer_comply/force_sensor.py`（`EnvForceExtractor`、`geom_kind`）。
- 训练日志：`/data/coding/dsrl/logs/cbf_seed2_20261122_2312.log`、`logs/cbf_seed5_20261130_1136.log`、`logs/multiseed_lane_b_auto.log`（可 grep `[CBF]`）；checkpoint 目录的 `.hydra/config.yaml` 与 tensorboard（若可读）。
- PG/SG：`v2_stuck_gated_2026-12-16/phase_gate_pilot/PG_HANDOFF_REPORT.md`、`v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/PREREG_SG.md` 与 `sg_core.py`。
- 数据与种子纪律文件：`AGENTS.md`、`ledger/QUARANTINE_ERRATA.md`。
- 规划背景（仅参考，已被“导师不要范围论文要 SOTA、不问细节”的最新定调超越的部分以本文为准）：`docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md`（含 §5 附则）。

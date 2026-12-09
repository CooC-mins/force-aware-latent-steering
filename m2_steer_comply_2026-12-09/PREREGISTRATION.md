# M2 Steer+Comply pilot 预注册（2026-12-09，先于一切 M2 行为数据产生）

> 状态：**FROZEN v1**。依据《M2-M4 执行书 Rev1.1（2026-12-09）》。本文件在任何 M2 训练/最终行为评估之前写入；后续主分析不得偏离。
> 与 M1 的关系：M2 pilot 是看到 M1 全部结果后启动的**新研究阶段**，不是追溯修改 M1b，也不是宣称原 M1 总 Gate 已通过。

## 1. 研究假设与 M1 结果原样引用

- **Gate-M1a：PASS**（508 条 I=0 episode act/obs hash 逐位一致，n01=n10=0）。
- **Gate-M1b：FAIL**。adm15 Δoe_ms_peak=−0.784 N（95%CI [−1.161,−0.422]，条件 1 通过），但 success(adm15)=0.718 < success(stop21)=0.720（条件 2 未通过）。不改写。
- **Gate-M1c：PASS**（+10mm 主判定：r=2.0 恢复率@16=0.730 [0.660,0.801]；full_gaussian=0.879 [0.823,0.929]；+15mm 单列 0.638/0.844；36,096 unique tries）。

**待检验假设**：Comply 提供物理柔顺与可恢复轨迹，Steer 负责在线选择成功模态；二者协同可能把 Oracle 可达性转化为在线行为和力指标收益。

**证据边界**：M1c 只证明既有候选空间中的事后可达性，不证明在线策略可学、可恢复或统计优效；pilot 只筛选是否值得扩量，不承担 SOTA/显著优效/稳定复现证明。

## 2. 方法精确定义（pilot 两训练臂 + 四冻结对照）

| 臂 | 状态 | 底层 | 策略 | 奖励 |
|---|---|---|---|---|
| Baseline | 23D | 无 | 冻结 DSRL 96w SAC actor（policy seed1 ckpt）→ 底座 DP（M1 Phase-0 原栈） | —（不训练） |
| Stop21 | 23D | ForceStop@21N | 同上 | — |
| Damp21 | 23D | ForceDamp@21N | 同上 | — |
| Comply15 | 23D | NormalAdmittance@15N | 同上 | — |
| Blind Steer Only | 23D | **无导纳** | 新 SAC（28D 直接噪声动作），训练种子 7101 | 仅任务奖励 |
| Steer+Comply（主方法） | **31D** | NormalAdmittance@15N | 新 SAC（28D 直接噪声动作），训练种子 7101 | 任务＋有界柔顺/力惩罚 |

**checkpoint 规则**：训练臂只用最终预算点 checkpoint；禁止按测试表现选最佳；训练日志最佳点不得替代 final。

## 3. 冻结配置（锁定，看到行为结果后不得修改）

### 3.1 底座与噪声动作（C1）
- 冻结底座 DP：`dppo/log/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt`，sha256 `e4b391aedc33e8a94bb5cbe25fc737159b64963f51bec22c5e3e104dc1e32373`；训练前后 state_dict 逐位一致（硬测试 9）。
- 噪声注入：与 M1c 同一语义——`DPPOBasePolicyWrapper(obs, w)` → `cond["noise_action"]=w`，DDIM eta=0、controllable_noise=True（无隐藏随机源）。
- **动作映射**：chunk 级 SAC actor 输出 a∈[−1,1]^28（tanh），**w = 2.0 × a 逐元素**（|w_i| ≤ 2.0，w_max=2.0）；训练中不得切换 1.5/2.0/full Gaussian。full_gaussian 的 M1c 结果仅作动机，不声称有界 w_max=2.0 与其完全等价。
- 不是在旧饱和 SAC actor 上叠加 ‖Δ‖≤0.25 残差；旧 trust_region=0.25（`steering/residual.py`，28D 噪声空间 L2 投影）仅作历史代码核查，不把 M1c 结果倒写成「旧 tr=0.25 已被证明是在线失败根因」。

### 3.2 NormalAdmittance（C2，锁定）
`f_th=15 N`、`k_adm=3e-4 m/N`、`beta_adm=0.65`、`d_max=0.015 m`、`output_max=0.05 m`；20Hz 控制步；保留下发动作旋转与夹爪维度；过载时阻断向内法向分量、保留切向分量，沿符号验证过的环境反力方向退让。实现 `src/steer_comply/admittance_wrapper.py`（与 Phase-0 逐位同一文件，含 2026-12-07 断言收窄 amendment）。

### 3.3 31D 接触记忆状态（C3）
每 chunk k 结束后由其 **4 个底层步的 post-step 力读取**构造 8D h_k：
- `h[0:3]` = mean_t f_ctl_vec(t) / 25.0（obj×(peg∪env) 环境→螺母净三维合力向量，世界系，corrected bulk extractor）；
- `h[3]` = max_t oe_ms(t) / 25.0（chunk 内 obj×env 组最大单接触范数）；
- `h[4:7]` = mean_t dp_yield(t) / 0.015（逐步导纳退让位移向量均值，未干预步为 0）；
- `h[7]` = #{t : ‖f_ctl_vec(t)‖ > 1N} / 4（接触活跃比例）。

下一 chunk 观测 = `[s_k, h_{k-1}]`（31D）；初始 `h_{-1}=0_8`。严禁当前 chunk 未来信息泄漏进当前动作（硬测试 6）。pilot 固定上述归一化；训练中记录 8 个分量的 min/max、p50/p95、饱和比例与 NaN/Inf（量纲失衡诊断用，不改归一化）。31D vs 23D 是正式核心机制消融（pilot 中由 Blind Steer Only 承担 23D 无导纳对照；pilot 若有效但不支持记忆收益，只能声称组合系统有效）。

### 3.4 奖励（C4，锁定）
每 chunk：`r_k = r_task,k − clip(0.15·yield_mag + 0.10·max(0,(F_peak−15)/15), 0, 0.25)/100`
- `r_task,k` = Σ_{t∈chunk} r_t，r_t 为 ObservationWrapperRobomimic 奖励（raw robosuite 稀疏成功奖励 − reward_offset=1）∈ [−4, 0]；
- `yield_mag` = mean_t ‖dp_yield(t)‖（m）；
- `F_peak` = max_t oe_ms(t)（N）；
- 分别记录 task/yield/force/total 四项；episode 级惩罚上界 Σ_k clip(·)/100 ≤ 0.25（硬测试 8）。
- Blind Steer Only：r_k = r_task,k（仅任务奖励）。
- 「激励相容」为设计假设与有界惩罚性质，不提前写成已证明严格回报排序。

### 3.5 SAC 训练配置（继承代码库默认，无网格搜索）
继承 `cfg/robomimic/dsrl_square.yaml` train 段（sha256 `69150f21…`）：tau=0.005、actor_lr=3e-4（critic 同）、batch_size=256、train_freq=1（每 chunk env step 更新）、utd=20、layer_size=2048、num_layers=3、use_layer_norm=True、discount=0.999、ent_coef=auto（−1）、target_ent=0.0、n_critics=2、critic 聚合=min。紧凑自实现（`m2_steer_comply_2026-12-09/m2_sac.py`），与默认差异只有：动作空间 28D 噪声、obs 23/31D、无 DSRL 的 diffusion-policy 耦合。
- 训练种子：两臂同用 **7101**（同一 actor 初始化，配对结构）。
- 训练 rollout episode seeds：`71010000 + ep_idx`（独立派生段，与全部 eval 段不相交；env.reset(seed) 与 torch/numpy/random 由 `EpisodeRNGSync.derive_seed(7101, ep_seed, salt="m2_pilot_train_v1")` 派生）。
- **预算（先到先停）**：每臂 ≤ 1000 episodes（≈100,000 chunk MDP steps；执行书 iteration 制换算：20×50 episodes）**且** ≤ 4 GPU·h；两臂并行合计 ≤ 8 GPU·h。若 GPU·h 先达，最终预算点 = 停止时最后完整 episode 后的 checkpoint（该点为预算定义内的 final，非按表现挑选）。checkpoint 每 100 episodes 存一次（防崩溃），评估只用 final。
- 训练期只监控 NaN/Inf、DP 冻结、符号断言、硬件/日志完整性；不按测试成功率挑 checkpoint。

### 3.6 评估（D2，锁定）
- eval seeds：**80100–80199**（100 个，全新配对；审计无碰撞，见 §6）。
- 偏移：**+10mm**（qpos[9]+=0.01 → sim.forward() → env.step(zeros(7))，与 Phase-0 逐位同协议）。
- RNG：`EpisodeRNGSync.derive_seed(1, ep_seed, salt="m1_phase0_v1")` per episode 播种（policy_seed=1 语义，与 Phase-0 配对）；每臂每 episode 独立派生；臂间共享初始状态。
- 每局 100 chunks × 4 步无早停；同步 RNG、共同 eval seeds；报告配对 Δ 与 95%CI（B=2000, rng=20261209）。
- 逐 episode 记录：success、首次成功步、oe_fti、oe_ms_peak、干预 step/episode、首次干预步、退让幅度、w 范数、逐 chunk 28D w 与 8D h（训练臂）、task/force/yield reward（适用时）、policy/training/eval seed、init_state_hash、act/obs hash、代码/config/checkpoint hash。
- 机制记录（不新增 rollout）：逐 chunk w/h/接触/退让/success 对齐日志；描述性比较在线噪声范数/接触状态/恢复转移与 M1c 候选统计异同。pilot eval seeds 与 M1c 的 141 困难种子不同批，**禁止直接相减称为「Oracle—在线差距」**，禁止把 28D 最近邻距离当作已选择成功候选区域的证据（严格同状态差距分析属条件式 E3，本次不做）。
- 四冻结对照臂用 M1 Phase-0 原栈评估（`run_phase0_gate.py`，policy seed1 ckpt sha256 见 run_header_1.json）；两训练臂用 `m2_steer_comply_2026-12-09/eval_m2_pilot.py`。

### 3.7 主终点与 pilot 放量门（D3，逐字锁定，全点估计，CI 不改判）
同时满足才允许**申请** M2 全量（不自动扩量）：
1. Δsuccess(Steer+Comply − Comply Only) ≥ +0.05；
2. success(Steer+Comply) > success(Stop21)；
3. Δsuccess(Steer+Comply − Baseline) ≥ −0.05；
4. Δoe_ms_peak 与 Δoe_fti 相对 Baseline 均 ≤ 0；
5. Δoe_ms_peak 与 Δoe_fti 相对 Blind Steer Only 均 ≤ 0；
6. 无 DP 权重变化、RNG/符号/日志完整性失败或灾难性数值异常。

判定：全过 → `pilot=pass_expansion_candidate`；任一行为条件失败 → `pilot=fail`（不调参、不训第二种子、不启动 M3，转路线 A+）；仅工程完整性失败 → `engineering_invalid`（修复经独立复核后可重跑受影响部分，记录 amendment，不改行为门槛）。不因 CI 跨 0 豁免点估计门，不因单一力指标改善豁免成功率门。逐 seed 原值、配对 Δ、95%CI、转移矩阵全报；pilot CI 不用于宣称非劣/优效。

### 3.8 停止规则
任务 D 完成后停止一切训练/rollout，提交报告与唯一 pilot 状态；E/F/G 为条件式，本次未授权。

## 4. 随机性层级声明（Rev1.1 要求）
- training seed（7101）控制：训练初始化、探索噪声、训练 rollout episode 序列；**1 个训练 run = 1 个训练样本**。
- eval seed（80100–80199）控制：配对测试的初始状态/采样序列；100 个 eval seeds ≠ 100 次独立训练。
- pilot 结论只限定于当前训练 run；任何跨 run 稳定性主张属于条件式 E（层级配对设计），本次不做。

## 5. 力指标精确口径（摘自 Phase-0 corrected 实现 `run_phase0_gate.py`/`force_sensor.py`）
- 接触组：obj×(peg∪env)（记 oe），逐接触三维力向量经 corrected **bulk** frame 访问器读取（正交、det≈+1、范数守恒，符号验证见 smoke/sign_test.json）。
- 控制采样：20Hz（dt=0.05s）；聚合区间 = 整局 100 chunks×4 = 400 底层步，无早停。
- `oe_ms(t)` = 该底层步 oe 组内最大单接触范数（post-step 读取）；**oe_ms_peak** = max_t oe_ms(t)，单位 **N**（峰值力，非时间积分）。
- `oe_sum_pegenv(t)` = 该底层步 oe 组逐接触范数之和；**oe_fti** = Σ_t oe_sum_pegenv(t) × 0.05s，单位 **N·s**——这是对「逐接触范数求和」序列在 400 个 20Hz 采样点上的**离散时间积分（黎曼和）**，不是连续积分、也不是峰值量。
- 主分析始终联合报告 success、oe_ms_peak、oe_fti 与逐 seed 配对转移矩阵；失败局完整保留，不用低接触失败局的低力值支持安全性主张。

## 6. seed 段审计（2026-12-09，数据产生前）
| 段 | 用途 | 碰撞审计 |
|---|---|---|
| 50000–50199 | M1 Phase-0 / 历史 eval（已用） | — |
| 60000–60049 | M0.5 校准（已用） | — |
| 71010000–71011000 | M2 训练 rollout（新派生） | 无碰撞 |
| 79000–79009 | M2 smoke | 无碰撞（全仓 grep） |
| 80100–80199 | M2 pilot 最终评估 | 无碰撞（全仓 grep） |
| 81000–81199 | M2 全量正式评估预留 | 无碰撞（全仓 grep） |

## 7. 代码映射与 SHA-256（冻结基线）
| 组件 | 路径 | sha256 |
|---|---|---|
| DP 噪声注入 | `utils.py` DPPOBasePolicyWrapper；`dppo/model/diffusion/diffusion.py`（controllable_noise, eta=0） | utils.py `2196909d…` |
| corrected extractor | `src/steer_comply/force_sensor.py` | `ce34fadf…` |
| NormalAdmittance | `src/steer_comply/admittance_wrapper.py` | `6aec256f…` |
| RNG sync | `src/steer_comply/rng_sync.py` | `363bbfca…` |
| Phase-0 评估入口（冻结对照臂） | `run_phase0_gate.py` | `65c250d8…` |
| Oracle 运行器（参考实现） | `run_oracle_m1c.py` | `65cfbcce…` |
| env 构建 | `env_utils.py` | `b285d851…` |
| 旧滤波对照 | `gate1_filters.py` | `5eacac08…` |
| 冻结底座 DP | `dppo/.../state_3000.pt` | `e4b391ae…` |
| DSRL/SAC 超参来源 | `cfg/robomimic/dsrl_square.yaml` | `69150f21…` |
| M2 新代码（chunk env/SAC/训练/评估/测试） | `m2_steer_comply_2026-12-09/` | **代码冻结时填入 `CODE_FREEZE.json`（训练启动前）** |
| run registry | `m2_steer_comply_2026-12-09/run_registry.csv` | 随 run 追加 |

## 8. 失败处置
- 任一硬测试失败 → 禁止训练/正式评估，修复后重跑全部硬测试。
- DP 权重变化 / RNG 或符号断言失败 / 日志完整性失败 → engineering_invalid 流程（§3.7）。
- pilot fail → 不调参、不训第二种子、不启动 M3；归档后转路线 A+；不把 M2 阴性写成在线 steering 普遍不可行。
- 归档：所有新 run 写入 `run_registry.csv`（config/code/checkpoint hash、预算、耗时）；逐 episode JSONL + checksums；只本地 commit/tag（建议 `m2-pilot-2026-12-09`），禁止 push。

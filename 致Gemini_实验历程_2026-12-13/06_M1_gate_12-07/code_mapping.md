# M1 代码映射清单（2026-12-07）

> 只读探查结果，覆盖：(a) Gate 0/1 接触力提取；(b) Gate 1 A ForceDamp/ForceStop 滤波器；(c) DSRL 训练/评估入口、ResidualSteering trust_region 定义、D2+ 离线数据路径。
> 所有路径相对仓库根 `/data/coding/dsrl`。

## 1. 接触力提取（Gate 0/1）

| 组件 | 位置 | 要点 |
|---|---|---|
| 逐接触原始提取 | `formal_reeval.py` `step_records()` L132–159 | 遍历 `sim.data.ncon`，`mujoco.mj_contactForce(raw_model, raw_data, i, res)`（L141），`fw = c.frame.reshape(3,3).T @ res[:3]` 转世界系（L142），`normal = frame[0]`（L143）；robosuite 绑定 `sim.model._model / sim.data._data`（L113） |
| 冻结指标聚合 | `contactgroup_analysis.py` | geom 分类 `gkind()` L30–43（None→peg、gripper0*→gripper、SquareNut*→obj、table/floor/mount→env）；分组 `group_of()` L45–53；per-step `sum_norms`/max-single L79–109；episode 聚合 L116–119：**object_env_fti = Σ(per-step sum_norms)×0.05s**、**object_env_ms_peak = episode 内最大单接触范数**；oe = obj×(peg∪env)（L105–106） |
| Gate 0 审计 | `gate0_force_audit.py`、`gate0_pilot_eval_v2.py` | A/G=0.386 覆盖率结论来源；同一 `step_records()` 提取器 |
| 计时基准 | `formal_reeval.py` L118–127 | 控制步长 0.05s（20Hz，每步 25 个物理子步）；FTI 单位 N·s |

## 2. Gate 1 A 滤波器与网格运行器

| 组件 | 位置 | 要点 |
|---|---|---|
| ForceReader | `gate1_filters.py` L13–66 | `read()` 逐接触 `mj_contactForce`，`fn=‖fw‖`；**oe_sum = obj×peg 逐接触范数求和**（L54–58），oe_ms 最大单接触，oe_normal 主导接触法向；ge_sum/ge_ms = gripper×{peg,env,robot} |
| ForceStopFilter | `gate1_filters.py` L100–114 | `force > T`（严格大于，L110）→ `a[:6]=0`（hold/zero pose），grip 维（index 6）不动 |
| ForceDampFilter | `gate1_filters.py` L117–133 | `force > T` → `scale = T/force`，`a[:6] *= scale`（方向保留） |
| 触发口径 | `gate1_grid_a.py` L221–232 | **动作前**读取 `fr_pre = reader.read()`，`flt.apply(a_raw, fr_pre["oe_sum"])`（pre-step、1 步延迟反应式）；step 后读 `fr_post` 作主指标 |
| Episode 循环 | `gate1_grid_a.py` L196–301 | `env.reset(seed=ep_seed)` → +10mm 偏移（L203–208）→ zero-action 同步 obs → `init_hash=md5(obs)[:12]`；100 chunks × ACT=4 步；`model.predict_diffused(obs_b, deterministic=False)`；无早停（ignore_done，400 步） |
| 偏移施加 | `gate1_grid_a.py` L163, L203–208 | `q[9] += 0.01`（SquareNut_joint0 qposadr=9）→ `sim.forward()` → `env.step(zeros(7))` 同步；+15mm 即 `q[9]+=0.015`（`make_gate1_jobs.py` L23–26） |
| 单测 | `gate1_filter_tests.py` | 触发模式、grip 维不变、hold≈zero-displacement |
| 干预分析口径 | `gate1a_intervention_analysis_2026-12-05/gate1a_intervention_analysis.py` L745–750 | authoritative marker = step[4] flag；trigger = oe_sum_pre > T |

**口径警示**：Gate 1 运行时 `ForceReader.oe` = **obj×peg only**；冻结指标 `object_env_*` = **obj×(peg∪env)**（2000 episodes 中 obj×env 实测零非零接触，两者数值等价，但代码路径不同）。

## 3. DSRL 训练/评估入口与噪声空间

| 组件 | 位置 | 要点 |
|---|---|---|
| 训练入口 | `train_dsrl.py` L40–201 | hydra `cfg/robomimic/dsrl_square.yaml`；`utils.load_base_policy`（`utils.py` L25–28）→ `DPPOBasePolicyWrapper`（L8–22，`__call__(obs, initial_noise)` → cond={state, noise_action} → `samples.trajectories`）；`DSRL(...)` L115–141；`CheckpointCallback` name_prefix='ft_policy' |
| Checkpoint | `logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/.../ft_policy_240000_steps.zip`（96 万底层步）×10 | 加载模式 `steering/train_m0.py` L90–92：`DSRL.load(path, env=None, custom_objects={"diffusion_policy": wrapper})`；`formal_reeval.py` L181 同 |
| SAC noise actor | `stable-baselines3/stable_baselines3/sac/policies.py` L25–207 | squashed Gaussian，tanh 输出 [-1,1]；`DSRL.predict_diffused`（`dsrl.py` L454–476）→ `unscale_action` → reshape (B,4,7) → diffusion_policy(obs, noise) |
| 噪声边界 | `env_utils.py` L203–218（`DiffusionPolicyEnvWrapper` Box ±1.5）；`cfg/robomimic/dsrl_square.yaml` L80 `train.action_magnitude: 1.5` | 无 `w_max` 字面量；28 维 = act_steps(4)×action_dim(7) |
| DDIM 注入 | `dppo/model/diffusion/diffusion.py` L266–322 | `x = cond["noise_action"]` 作 DDIM 初始噪声（L284–287），ddim_steps=8，eta=0 |
| 底座 DP 权重 | `dppo/model/diffusion/diffusion_eval.py` L21+ | `base_policy_path` = square_pre_diffusion_mlp_ta4_td100_ddim-100steps/state_3000.pt |

## 4. ResidualSteering 与 trust_region 核查

| 组件 | 位置 | 要点 |
|---|---|---|
| ResidualSteering | `steering/residual.py` L12–83 | 23→128→ReLU→128→ReLU→28，末层零初始化（L36–38，Δ≡0 与底座逐位一致） |
| **trust_region=0.25 定义** | `steering/residual.py` L53–72 | **per-sample L2 范数（28 维展平向量）上的径向 rescale 投影**（`scale=(tr/norm).clamp(max=1)`，radial rescale，**不是逐维 clip**，且在 forward 内部而非事后）；sat/trunc 统计 L65–71 |
| SteeringNoiseWrapper | `steering/wrapper.py` L17–51 | 冻结底座参数（L24–26）；`steered_noise`（L32–37）= initial_noise + Δ；缓存 `last_obs/last_base_noise/last_delta`（L45–48） |
| 各版 tr | v1=0.5（`steering/pilot_run.py:58`）；v3/v4a/v5=0.25（`pilot_v4a_run.py:73`、`pilot_v5_run.py:65`） | D2/D2+ RUNS 表记录一致 |

## 5. D2+ 离线诊断（C(s) 消融复用点）

| 组件 | 位置 | 要点 |
|---|---|---|
| 池化数据 | `steering/d2plus.py` `RUNS` L42–47 + `load_run_pool` L71–86 | v2/v3/v4a/v5 buffer npz（`steering_pilot_{v2,v3}/buffer_iter_*.npz`、`steering_pilot_{v4a,v5}/buffer_warmup.npz+buffer_iter_*.npz`），1300 eps / 130000 chunks；keys：obs(23), base_noise(28), delta_used(28), oe_sum_steps(4), ep_seeds；标签 = remaining oe_fti 精确标签（`remaining_labels` L58–68） |
| CostCritic | `steering/cost_critic.py` L12–25 | 51→256→256→1，`forward(obs, noise)` cat 后过 MLP；**noise_dim=0 时等价于 23 维纯状态输入（C(s) 消融直接复用）** |
| LORO 4 折 | `steering/d2plus.py` `train_fold` L95–153 | leave-one-run-out；Huber = `smooth_l1_loss(beta=1.0)`（L126）；Adam 3e-4、mb 8192、5000 步；`fold_seed = SEED + crc32(name)`（L89–91）；naive = 训练池均值常数预测 |
| pairwise ranking | `steering/d2plus.py` L156–181 | 1e6 随机对、平局不计、bootstrap B=1000 CI |
| 冻结 C(s,Δ) 结果 | `d2plus_2026-12-05/d2plus_results.json` | Huber ratio 0.6733/0.5984/0.4430/0.6614（v2/v3/v4a/v5），median pairwise acc 0.847（CI 下限 0.826） |

## 6. Steering pilot 评估（pre/post 配对参考）

- `steering/pilot_v4a_run.py` L142–224 / `pilot_v5_run.py` L169–251：eval seeds 60000–60099；`offset_sync`（+10mm，qpos[9]）；100 chunks 无早停；`predict_diffused(deterministic=False)`；chunk 记录 obs/base_noise/delta_used/oe_sum_steps/c_chunk/ep_seed。
- `paired_diff`（`steering/pilot_run.py` L185–195）按 ep_seed 配对；`check_paired_stops`（L266–291）禁非配对比较。
- 环境：`/data/miniconda/envs/dsrl/bin/python`（py3.10，torch 2.4.0+cu121，CUDA 可用；stable_baselines3 解析到本仓库 `stable-baselines3/` editable 副本）。

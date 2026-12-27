RECOMMENDED_MAIN_LINE: Controlled_CBF_v2_WarmStart_Then_GateRoute_With_Basin_Disclosure

---

## 一、源码与日志取证核查（简报 §3 与代码审计）

> **只读边界声明**：`logs/` 与 `*.jsonl` 被 `.gitignore` 屏蔽，只读工具无法直接打开 `logs/cbf_seed2_*.log`、`logs/cbf_seed5_*.log` 及 `pg_episodes.jsonl` 原始行；但已逐行核对 `cbf_reward_wrapper.py`、`train_dsrl.py`、`train_dsrl_cbf.py`、`resume_dsrl_cbf.py`、`env_utils.py`、`utils.py`、`src/steer_comply/force_sensor.py`、`dsrl.py`、`off_policy_algorithm.py`、`buffers.py`、`base_class.py`、`subproc_vec_env.py` 与 `pg_analysis.json`/`pt_analysis.json`/`gate_design_offline_check.json`。

### 1. 简报 §3 结论核实（确凿成立）
1. **惩罚几乎 0 触发的机理在源码中完全坐实**：
   - `train_dsrl.py` 与 `train_dsrl_cbf.py` 仅差 `CBFRewardWrapper(env, f_max=400.0, alpha=0.001)`；两者均未设置 `cudnn.deterministic` 或 `torch.use_deterministic_algorithms(True)`。
   - `CBFRewardWrapper` 套在 `ActionChunkWrapper` **外层**（`train_dsrl_cbf.py:73-74`）：`ActionChunkWrapper.step()` 内部连跑 4 个底层 env step 后才返回一次，`CBFRewardWrapper.step()` 只在 chunk 第 4 步末读一次 `sim.data.cfrc_ext`（前 3 步完全盲区），且读的是 `['gripper0_eef','gripper0_rightfinger','gripper0_leftfinger']` 三刚体绝对值累加模长（与评测 `EnvForceExtractor` 的 `obj×(peg∪env)` 接触力 `oe_sum_pegenv` 对象完全不同），阈值 `400 N` 远高于 `oe` 重尾 `p99=67.1 N`。
2. **`fixed_force_penalty` 与 `baseline` 权重差异的真实来源**：
   - 在 `penalty≈0` 条件下，两者差异源于 **RL 训练非确定性与探索轨迹分叉**（`SubprocVecEnv` 调度/浮点非确定性 + `seed` 早期微扰在 `utd=20`、随机初始化 `actor`/`critic` 下被放大，落入不同局部策略盆地 `Basin A` vs `Basin B`）。**绝不可在论文中继续将旧 `models_cbf` 称为“force-regularized expert”**，否则审稿人一核源码/日志即构成事实性错误拒稿。
3. **补充发现的简报遗漏细节（`dsrl.py` 保存/加载）**：
   - `DSRL._get_torch_save_params()`（`dsrl.py:372-377`）保存 `["policy", "actor.optimizer", "critic.optimizer", "critic_noise"]` 及 `ent_coef_optimizer`/`log_ent_coef`，**漏掉了 `critic_noise.optimizer`**。`DSRL.load()` 时 `actor`/`critic`/`critic_noise` 权重和 `actor/critic` 优化器状态可恢复，但 `critic_noise` 的 Adam 动量会重置（次要问题，因 `noise_critic_grad_steps=10`，但暖启动必须知情）。

### 2. `resume_dsrl_cbf.py` 与 `utils.collect_rollouts` 的 6 个真实 Bug
1. **Bug 1（`done=True` 时 `next_obs` 错位）**：`SubprocVecEnv._worker`（`subproc_vec_env.py:39-44`）在 `done=True` 时把终态存进 `info["terminal_observation"]` 并立刻 `env.reset()`，返回的 `next_obs[i]` 是**下一局初始观测**。`resume_dsrl_cbf.py:143-150` 与 `utils.py:182-194`（`collect_rollouts`）均未做替换，直接把新局初态存进 `replay_buffer.add(..., next_obs=next_obs)`。
   - *为何之前没炸*：`ActionChunkWrapper.step()`（`env_utils.py:194`）硬编码 `return obs, reward, done, False, info`（`truncated=False`），导致 `TimeLimit.truncated` 恒为 `False`，`dsrl.py:310` 中 `(1 - replay_data.dones)` 在 `done=1` 时恰好把 `next_q_values` 乘 0 掩盖了错误。但只要修复 `truncated=True`，该 bug 会立刻污染所有超时局 Q target。
2. **Bug 2（`reset_num_timesteps=False` 导致总步数翻倍，致命）**：`base_class.py:417-420` 在 `reset_num_timesteps=False` 时执行 `total_timesteps += self.num_timesteps`。`ft_policy_240000_steps.zip` 内 `num_timesteps=240000`，`resume_dsrl_cbf.py:42,158` 传 `TARGET_TIMESTEPS=338000`，实际会跑到 `240000 + 338000 = 578000` 步（多训 33.8 万步而非 9.8 万步）。
3. **Bug 3（`final_offline_step()` 陷阱）**：`resume_dsrl_cbf.py:154` 调用 `final_offline_step()`（`buffers.py:114-125`）。当前 `offline_mix_ratio=-1` 暂不触发，但一旦开启混合采样会永久锁死 50% batch 只采初始 1 万步冷样本。
4. **Bug 4（手动 warmup 与 `_setup_learn` 脱节）**：`DSRL.load(..., force_reset=True)` 置 `_last_obs=None`（`base_class.py:721`）；手动 loop 不推进 `model.num_timesteps` 也不更新 `model._last_obs`，进 `model.learn()` 时 `_setup_learn`（`base_class.py:424-428`）再次 `env.reset()` 丢弃未完局，且 `LoggingCallback` 步数断档。
5. **Bug 5（`dsrl.py:421` 暖启动探索陷阱）**：若直接用 `learning_starts > num_timesteps` 做预填，`_sample_action` 会走 `self.action_space.sample()`（均匀随机噪声）而非已收敛的 `actor.predict`，会毁掉前期的正常抓取轨迹，拿不到高接触/插入样本。
6. **Bug 6（`baseline -> CBF-v2` 跨奖励暖启动的 Critic Shock，最致命）**：`baseline_240k` 的 `critic`/`critic_noise` 拟合的是无罚奖励回报（单步 `-1/0`，成功局总回报约 `-100`，失败局约 `-400`），且 240k 步时 `ent_coef` 与 Adam 二阶矩 $v_t$ 已高度收敛。若不先做 **Critic-only Burn-in** 就以 `utd=20` 更新 `actor`，`actor` 会被过时的高力 Q 值或 TD 梯度尖峰打飞，直接破坏 `easy_ret`。

### 3. 正确的暖启动（`baseline_240k -> CBF-v2`）与 Replay 预填规范
**结论：正式学习必须走 SB3 原生 `OffPolicyAlgorithm._store_transition`（即 `model.learn` 内部 `collect_rollouts`）；预填阶段也应复用 `_store_transition`（或显式按 `off_policy_algorithm.py:478-493` 替换 `infos[i]["terminal_observation"]`），严禁沿用 `utils.collect_rollouts` 和 `resume_dsrl_cbf.py` 的手写循环。**

正确三阶段代码模式（伪代码）：
```python
model = DSRL.load(BASE_240K_CKPT, env=env, device=cfg.device,
                  custom_objects={"diffusion_policy": base_policy})
model.diffusion_policy = base_policy
# 0) 重置优化器动量（防旧收敛态小 v_t 在新奖励下梯度爆炸）并设温和 ent_coef 下限
reset_adam_optimizers(model, actor_lr=1e-4, critic_lr=3e-4)  # actor_lr 降为 1/3
with th.no_grad():
    if model.log_ent_coef is not None:
        model.log_ent_coef.clamp_(min=math.log(0.02))

# 1) Replay 预填（用当前 actor 随机采样 deterministic=False，不用 uniform random）
total_steps, cb = model._setup_learn(total_timesteps=N_TRAIN_ADDITIONAL, reset_num_timesteps=False)
# _setup_learn 已重置 env 并设好 model._last_obs
for _ in range(N_PREFILL_SB3_STEPS):  # 例: 2500 steps * 4 envs = 10k chunks = 40k env steps
    with th.no_grad():
        unscaled, _ = model.predict(model._last_obs, deterministic=False)
        scaled = model.policy.scale_action(unscaled)
        noise = th.as_tensor(model.policy.unscale_action(scaled), device=model.device, dtype=th.float32)
        obs_t = th.as_tensor(model._last_obs, device=model.device, dtype=th.float32)
        action = model.diffusion_policy(obs_t, noise.reshape(-1, 4, 7), return_numpy=False)
        action = action.reshape(-1, 28).cpu().numpy()
    new_obs, rewards, dones, infos = env.step(action)
    model.num_timesteps += env.num_envs
    model._store_transition(model.replay_buffer, action, new_obs, rewards, dones, infos)

# 2) Critic & Critic_Noise Burn-in（冻结 actor 与 ent_coef，只校准 Q 与 Q_noise 到新力惩罚口径）
freeze_params(model.actor, True)
saved_actor_steps = model.actor_gradient_steps
model.actor_gradient_steps = 0  # 或显式跑只含 critic + critic_noise 的 2000~4000 grad steps
run_critic_only_burnin(model, gradient_steps=3000)
freeze_params(model.actor, False)
model.actor_gradient_steps = saved_actor_steps

# 3) 正式联合微调（传增量步数；可选加轻度 KL/L2 锚定到 frozen baseline actor）
model.learning_starts = 0  # 关键：防止 _sample_action 退回 action_space.sample()
model.learn(total_timesteps=N_ADDITIONAL_STEPS, callback=callbacks, reset_num_timesteps=False)
```

---

## 二、简报 §5 / §5.1 因果归因审查与零 GPU 判别分析

### 1. §5 与 §5.1 的核心因果混淆（为何“冷交接折损”不能靠 12/24 vs 2/24 证明）
1. **碰撞/选择偏差（Collider / Post-Treatment Selection Bias）**：`ci=50` 组 24 局是按 **“baseline 在 `0..49` 未成功且未在 `20..49` 触发 StallGate”** 事后筛选的子集。这不仅选中了 `baseline` 在前 50 chunk 失败的局，而且**排除了前段有高力停滞的局**（多数是 `baseline` 早期抓空、偏离或低力游荡，而非“推深卡死”）。与此同时，`CBF_t0` 从 `t=0` 走的是完全不同的随机/策略轨迹，其中 11/12 在 `<=50` chunk 就已锁存成功——**这是用 `CBF_t0` 的“t=0 预防性成功（从未进入失败态）”去对比 `StallGate` 在“baseline 已失败态”上的“t=50 事后救援”**，不是同一因果对照。
2. **`pg_analysis.json` 已经否定了“主要是 ci=50 剩余时程不足”**：请看一个被简报忽略的已有数字——`ContactGate` 在 PG 中位切换时刻为 **`ci=16`**（剩余高达 **84 chunks**！），但它的 `hard_rec` 也只有 **0.2245（11/49）**，同样远低于 `CBF_t0` 的 **0.5510（27/49）**！这直接说明：**早在 `ci=16` 之前，`baseline` 与 `CBF_t0` 在约一半的 hard 局上就已经分叉到不同的抓取/对准状态盆地了**，既不只是 `ci=50` 剩余时程问题，也不全是后期“推深”。

### 2. 仅用冻结 `pg_episodes.jsonl` 的零 GPU 判别分析（3 步精确公式）
`eval_pg_handoff.py:138` 在每个 arm 的每个 chunk 均落盘 `[ci, eef_z_round6, disp_mm_round4, f_mean_round4, succeeded_bool]`。对 49 个 `baseline`-hard 种子 $i \in \mathcal{H}$，零仿真直接算以下 3 个量：

1. **反事实纯时程截断上界（检验“剩余时程是否能解释缺口”）**：
   对 `CBF_t0` 救回的 27 局，记其首次成功 chunk 为 $T_{\text{CBF}}(i)$，首次显著接触 chunk 为 $t_{\text{con}}(i) = \min\{c : f_{\text{CBF\_t0}}(i,c) \ge 0.8\}$。在纯“接手重置时程、无状态恶化”零假设下，切换点 $s_i$ 处仅因剩余时程不够导致的截断上界为：
   $$\hat{N}_{\text{rem}}(g) = \sum_{i \in \mathcal{H},\, \text{CBF\_t0}(i)=1} \mathbb{I}\!\big(s_i^{(g)} + T_{\text{CBF}}(i) < 100\big), \quad \hat{N}_{\text{rem,adj}}(g) = \sum \mathbb{I}\!\big(s_i^{(g)} + (T_{\text{CBF}}(i) - t_{\text{con}}(i)) < 100\big)$$
   将实际救回数 $N_{\text{obs}}(g)$（CG=11, SG=7）与 $\hat{N}_{\text{rem}}(g)$ 对比：差距 $\hat{N}_{\text{rem}}(g) - N_{\text{obs}}(g)$ 即**剥离剩余时程截断后纯粹由“前段轨迹/状态恶化”解释的折损下界**。
2. **无混杂的同前缀早切 vs 晚切自然实验（`ContactGate` vs `StallGate` 逐对拆解）**：
   因两臂在 $\min(s_i^{\text{CG}}, s_i^{\text{SG}})$ 之前走**逐位相同**的 `baseline` 轨迹，在 $i \in \mathcal{H}$ 上构造 $2\times 2$ 配对表（特别提取 `CG=1, SG=0` 与 `CG=0, SG=1` 不一致对），并计算切换前状态量：
   $$\text{FTI}_{\text{pre}}(i, s_i) = 0.2 \sum_{c=0}^{s_i-1} f_{\text{base}}(i,c), \qquad \bar{f}_{\text{early}}(i) = \frac{1}{15}\sum_{c=0}^{14} f_{\text{base}}(i,c), \qquad \Delta z_{\text{base-cbf}}(i, c) = |z_{\text{base}}(i,c) - z_{\text{CBF\_t0}}(i,c)|$$
   - 若在 $s_i^{\text{SG}}=50$ 的 24 局中，`CBF_t0` 赢而 `SG` 输的局满足 $\text{FTI}_{\text{pre}}(i,15) \approx 0$ 且 $\Delta z_{\text{base-cbf}}(i, 15)$ 大 $\rightarrow$ 证明主要是 **chunk 0–15 早期抓取/对准分叉**（`baseline` 根本没抓好，不是 50 步卡深）；
   - 若在 `[20,50)` 之间，`(CG=1, SG=0)` 显著多于 `(CG=0, SG=1)` 且随 $\text{FTI}_{\text{pre}}(i, s_i^{\text{SG}}) - \text{FTI}_{\text{pre}}(i, s_i^{\text{CG}})$ 增大而救援率下降（Spearman $\rho$ / logistic 回归斜率 $<0$）$\rightarrow$ 才严格证明 **延迟交接的几何/接触状态恶化效应**。
3. **重加权匹配检验**：用 Logistic 倾向得分 $e(X_i) = P(\text{CBF\_t0 先于 } c=20 \text{ 成功/接触} \mid z_0,\dots,z_{10}, f_0,\dots,f_{10})$ 在 `ci=50` 子集内部核对可观测早期轨迹是否已失衡，避免把早段状态差异误归因为 `ci=50` 交接损伤。

---

## 三、明确反对简报中的设计及理由

1. **反对把路线 A（用零惩罚旧 `models_cbf` 纯扩跑 27h）作为独立顶刊主线**：
   第 3 节已证明 `models_cbf` 惩罚几乎为 0，它只是另一条随机 RL 盆地。如果不补做真正对齐 `oe` 力的受控训练 `CBF-v2`，全篇用 `models_cbf` 讲“力安全正则专家 vs 标称专家”会被审稿人一票否决（诚信与科学有效性与实际机制不符）。
2. **反对简报 §4 在 `0mm` 沿用 SG 的 Step2 门（`d_easy(Route - CBF_t0) > 0`）**：
   `0mm` 上旧 CBF（`0.829`）本就强于 `baseline`（`0.781`），且 `PhaseStallGate` 在 `0mm` 极少触发（大量局顺滑完成）。强迫在 `0mm` 证明 `Route` 的 `easy_ret` 显著高于一个本来就 `0.83` 的模型且 `Δsucc` 过 0，既不合理也无统计功效。跨偏移必须采用**非对称门**（见第六节）。
3. **反对简报 `CBF-v2` 沿用平方超额惩罚 `(F-F_th)^2` 且不设上限**：
   `oe` 力是极强零膨胀重尾（`p75=0.155 N`，`hard p99=67.1 N`，尖峰可 >150 N）。平方惩罚一旦遇到 100 N 尖峰，单步罚 `-0.01*95^2 = -90`（单 chunk `-360`），直接超过整局成败总回报差（`~300`），会导致 Q 爆炸和策略退缩（不敢下压，毁 `easy_ret`）。
4. **反对简报对 `n=200/300` 功效的乐观预设及直接烧 `sealed n=200` 冲微弱效应**：
   按 PT `V1` 实测（`+17/-7`，24 对不一致，`Δ=+0.050`，`SE=0.0242`）：
   - `n=200` 时单侧 2.5%（95% CI lo > 0）功效仅 **~54%**；
   - `n=300` 时 `SE=0.0198`，功效也仅 **~71%**（要达到 80% 功效需 `n≈370–400`，或真实效应 `Δ >= +0.065`）；
   - `sealed n=200` 只有在方法真实增益 **`Δ >= +0.075`（如 +15pp/-0pp 或 +20/-5）** 时才有 ~80%+ 把握！绝不能在效果只有 `+0.03~0.05` 时开封 `sealed 81000-81199`。
5. **反对在 `CBF-v2` 尚未跑出单种子有效前就承诺“一定要路由”或提前预留 B4 14.7h 跨偏移**：
   如果真正对齐 `oe` 力的 `CBF_v2_t0` 自己就能在 `+10mm` 拿到 `succ >= 0.82` 且 `easy_ret >= 0.94` 且降 FTI，**单策略微调击败 baseline 就是更干净、更强的 SOTA 论文**；只有当受控 `CBF-v2` 同样呈现“高恢复（`hard_rec >= 0.40`）但毁 `easy_ret`（`<0.90`）”的帕累托冲突时，双专家物理门路由才具有不可替代的必要性。

---

## 四、主推路线与分叉决策树（按“顶刊说服力 / GPU 小时”排序）

### 优先级排序
1. **第一主推：`Controlled_CBF_v2_WarmStart_Then_GateRoute_With_Basin_Disclosure`**（先低成本受控验证 `CBF-v2`：若单策略直接帕累托支配则推“per-step 真实接触力正则扩散潜策略微调”，若呈“强恢复+伤 easy”则推“受控力专家 + 稀疏物理停滞门路由”；同时把已有 `CBF_old` 诚实重命名为 `DSRL-AltBasin` 作为“多盆地策略多样性”消融对照）。
2. **第二备选（仅当 SG 18:10 强 PASS 且 `Δsucc >= +0.07`）**：先补 1-seed 受控 `CBF-v2` 验证真假机制（~6–8h），再对最优策略（`CBF-v2` 或 `Route`）做跨偏移非对称矩阵与 `sealed`。
3. **不推荐**：直接用 `CBF_old` 跑 27h（机制解释已穿孔）；或新开第 2 任务从零训 DP+DSRL（8–10 天/任务，ROI 极低，不建议）。

### 明确触发条件与硬熔断
- **分支 1：若今晚 18:10 SG PASS（`Δsucc` 95% CI lo > 0 且 `easy_ret >= 0.94`）**：
  - 不立刻砸 27h 跑 A1–A3；先锁存 SG 结果为“**无惩罚多盆地（`AltBasin`）物理门路由可行性证明**”。
  - 紧接着执行 **受控 `CBF-v2`（阶段 B0+B1，1 seed 快速验证，先只跑 `ps=2` 或 `ps=1` ~7–8h）**，证明“真实 `oe` 力惩罚（同起点同种子唯一变量）”能否比随机 `AltBasin` 更强、或揭示其帕累托边界，彻底堵死审稿人 §3 质疑。
- **分支 2：若今晚 18:10 SG FAIL（未过主门）**：
  - 立即宣告旧 `models_cbf` 路由路径止损（不扩 A1–A3，直接省下 27h），**全面切换至阶段 B0+B1（`CBF-v2` 受控暖启动）**。
- **分支 3：B1（1-seed `CBF-v2` 快筛）硬熔断**：
  - 最多允许 **2 轮**超参调整（每轮先过 10 分钟预检再开训，训练仅 **20k–25k SB3 步** ≈ 2.2–2.7h，不是 4.5h！因为是从 240k 暖启动而非从零训；评测 `n=200` 单 `ps` 约 4.5h）。
  - **熔断条件**：若两轮后 `CBF_v2_t0` 相对同 `ps` 的 `baseline` 既未呈现 **（`Δsucc >= +0.06` 或 `hard_rec >= 0.40`）**，又未显著降 FTI（上界 `< 0`），说明在冻结 `base_policy` + 0mm 训练框架下力奖励无法产生超越盆地随机性的恢复力 $\rightarrow$ **立即熔断停止新训练**，转回论文“双瓶颈 + 多盆地多样性路由 + 评测协议”诚实定位（或仅对已有 `SG` 做高功效检验）。

---

## 五、`CBF-v2` 奖励设计与 10 分钟开训前预检规范

### 1. Wrapper 位置与力口径（彻底修复 §3 缺陷）
- **位置**：必须放在 `ActionChunkWrapper` **内层**（`ObservationWrapperRobomimic -> OEForcePenaltyWrapper -> ActionChunkWrapper`），确保每个 4 步 chunk 内的 **全部 4 个 env step** 都独立计算惩罚并由 `ActionChunkWrapper` 累加，不错过 chunk 中间接触尖峰。
- **力度量**：直接使用 `EnvForceExtractor`（`src/steer_comply/force_sensor.py`）的 **`oe_sum_pegenv`**（或只计算 `(obj, peg|env)` 对的 `mj_contactForce` 范数之和，训练前单测断言与 `EnvForceExtractor.read()["oe_sum_pegenv"]` 误差 `< 1e-10`），彻底对齐评测口径。

### 2. 基于 `oe` 零膨胀重尾分位数的惩罚函数与初值
已知任务回报：`ObservationWrapperRobomimic` 中 `r_task ∈ {-1.0, 0.0}`/step（`-4.0`/chunk），成功局总回报约 `-100`，失败局约 `-400`，成败回报差 **$\Delta R_{\text{succ-fail}} \approx +300$**；`oe` 分布为 easy(10..24) `p75=0.155, p90=2.14, p95=6.33, p99=17.8 N`；hard(10..44) `p75=6.61, p90=25.6, p95=37.6, p99=67.1 N`。

采用 **死区 + 截断 Huber 超额惩罚**（每 env step，严禁无界平方）：
$$r_{\text{pen}}(F) = -\beta \cdot \min\Big(\text{Huber}_\delta\big(\max(0,\, F - F_{\text{th}})\big),\; C_{\text{max}}\Big), \quad \text{其中 } \text{Huber}_\delta(x)=\begin{cases}\frac{x^2}{2\delta}, & x \le \delta \\ x - \frac{\delta}{2}, & x > \delta\end{cases}$$

- **推荐初值**：
  - $F_{\text{th}} = 5.0\text{ N}$（高于 easy `p90=2.14 N`，过滤 ~93% 正常推进与 `0.155 N` 残余接触，保留 `easy` 零惩罚通道）；
  - $\delta = 5.0\text{ N}$（在 5–10 N 过渡区平滑二次，10 N 以上转线性）；
  - $\beta = 0.02\text{ N}^{-1}$，$C_{\text{max}} = 40.0$（对应截断力 $\approx 47.5\text{ N}$），从而 **单步最大惩罚严格封顶为 `-0.80`**（`-3.20`/chunk，不超过单步 `-1.0` 任务惩罚，绝对不炸 Q）。
  - *量级核对*：`F=10 N` 时罚 `-0.05`/step；`F=25 N`（hard p90）罚 `-0.35`/step；`F=40 N`（hard p95+）罚 `-0.65`/step；硬卡阻局累计约 `-25 ~ -45`（占成败差 8%–15%，足以改变策略避卡），正常 easy 局累计 `< 2.0`（可忽略）。
- **额外安全锚（防毁 easy）**：暖启动时 `actor_lr` 降至 `1e-4`（原 `3e-4`），`utd` 从 `20` 降至 `10`（或加轻量 BC/KL 锚 $\lambda_{\text{KL}}\, D_{\text{KL}}(\pi_\theta \| \pi_{\text{base\_240k}})$ 仅在低力状态或全局微弱约束 $\lambda=0.01$）。

### 3. 开训前 10 分钟预检方法（强制通过才准启动训练）
用加载好的 `baseline_240k` 跑 **100 个 0mm rollout 局**（`deterministic=False`，`n_envs=4` 约 5–8 分钟）+ 检查 wrapper 步级日志：
1. **非零且不过量判据**：
   - `0mm` 全体 step 触发率 $P(F > F_{\text{th}}) \in [2\%,\; 20\%]$（若 `< 2%` 则降 $F_{\text{th}}$ 至 `3.0 N`；若 `> 25%` 升至 `8.0 N`）；
   - `0mm` 失败局的惩罚均值 $|\bar{P}_{\text{fail}}| \ge 3\times |\bar{P}_{\text{succ}}|$ 且 $|\bar{P}_{\text{succ}}| \le 5.0$（确认惩罚精确打在失败/高力局而不打伤正常局）；
   - 最大单 chunk 惩罚 $\ge -3.20$，无 NaN/Inf。
2. **快速训练判据（跑 20k–25k SB3 步）**：每 4k 步（1.6 万底层步）eval 一次 0mm 成功率不低于 `baseline - 0.03`，且训练 `[CBF-v2]` 日志中 `violation_rate` 与 `force_mean` 随步数出现单调下降趋势。

---

## 六、公平对照臂、统计门、样本量功效与多重性设计

### 1. 4 臂上限内的公平对照矩阵（分阶段配置）
不要在同一批 4 臂里硬塞互相矛盾的参照，建议如下设计：
- **阶段 B1/B3（+10mm 确证阶段，4 臂上限）**：
  1. `baseline`（标称 DSRL）
  2. `CBF_v2_t0`（新专家从 `t=0` 全程跑——**回答“单策略是否已经够强”**）
  3. `Route_v2`（`PhaseStallGate` 路由 `baseline -> CBF_v2`——**回答“路由是否比 `CBF_v2_t0` 更保 easy / 比 `baseline` 更救 hard”**）
  4. `CBF_old_t0`（或 `Route_old`）——作为 **“无力惩罚同架构盆地对照（AltBasin）”**，直接回应 §3！
- **阶段 B4（跨偏移矩阵，4 臂）**：`baseline`、`CBF_v2_t0`、`Route_v2`、`Timer20_v2`（或 `CBF_old_t0`）。

### 2. 跨偏移非对称主门设计（解决 0mm 困境）
按偏移物理角色拆开预注册主门（不可全偏移硬套同一公式）：
- **在困难偏移块（`+5mm`, `+10mm`, `+15mm`）**：
  - **若主推 `Route_v2`**：沿用固定顺序层级门（FWER $\alpha=0.05$）：
    - Step 1（优效）：$\Delta \text{succ}(\text{Route\_v2} - \text{baseline})$ 单侧 97.5%（双侧 95%）CI 下界 $> 0$；
    - Step 2（保易条件门）：在 baseline-easy 子集上 `easy_ret >= 0.94` 且 $\Delta \text{easy}(\text{Route\_v2} - \text{CBF\_v2\_t0})$ 95% CI 下界 $> 0$；
    - 次级安全门：$\Delta \text{FTI}(\text{Route\_v2} - \text{baseline})$ 95% CI 上界 $< 0$（同步报单位时间力率 `force_rate` 与公共窗口 FTI）。
  - **若主推 `CBF_v2_t0`（单策略胜出路径）**：Step 1 同上；Step 2 改为 `easy_ret >= 0.94`（或与 `baseline` 非劣界 $-\delta = -0.03$ 的 95% CI 下界 $> -0.03$）+ `ΔFTI` 95% CI 上界 $< 0$。
- **在标称 `0mm` 块（非劣效保护门，Non-inferiority）**：
  - `0mm` 检验目的不是证明路由比 `CBF` 更高，而是证明 **“安全机制在标称工况下不倒退（Do-no-harm）”**：
  - 主门：**$\Delta \text{succ}(\text{Cand} - \text{baseline})$ 双侧 95% CI 下界 $> -0.03$（非劣界 3pp）** 且 `easy_ret >= 0.95`，且 `ΔFTI` CI 上界 $\le 0$（不增力负荷）。

### 3. 样本量功效、`sealed n=200` 评估与多重性处理
1. **功效现实评估（基于配对 McNemar 方差 $\text{Var}=\frac{p_{01}+p_{10}-\Delta^2}{n}$）**：
   - 若真实效应仅 $\Delta = +0.050$（不一致率 ~0.12）：`n=200` 功效仅 **~54%**，`n=300` 功效仅 **~71%**；需 `n=380–400` 才能到 80% 功效。
   - **因此**：新训练的 `CBF-v2` / `Route_v2` 在纯训练阶段必须把目标设在 **$\Delta \ge +0.065 \sim +0.080$**（此时 `n=300` 功效 **83%–92%**，`n=200` 功效 **70%–84%**）。
2. **`sealed 81000-81199`（n=200）够不够？**
   - 如果候选的真实净增益只有 `+0.03~0.05`，`sealed n=200` **功效严重不足**，贸然启封等于赌抛硬币；
   - 只有当独立新段（`n=300`）已实证 $\Delta \text{succ} \ge +0.07$（或“成功非劣 + FTI 大幅显著下降 $\Delta\text{FTI} < -15$”作联合/分层主终点）时，`n=200` 才足以作为干净的盲测终审主表。若用户日后批准扩增新盲测段，另起一段全新未曝光 `n=300` 与 `sealed 200` 并列报告（绝不事后拼接）。
3. **多重性处理（干净且不浪费功效）**：
   - **单主候选原则（M=1）**：只把唯一最终冻结主推方法（`CBF_v2_t0` 或 `Route_v2` 之一，二选一在 B1/B2 冻结）设为确证主候选，其余臂全部标为机制参照/消融臂，免除 `M=2` Bonferroni 损失。
   - **跨偏移多重性**：用 **Fixed-Sequence Gatekeeping（固定顺序门控，无需 Bonferroni 折半）**：① 先测 `+10mm` 主块（$\alpha=0.05$）；② 仅当 ① 通过，再测 `0mm` Do-No-Harm 非劣门（$\alpha=0.05$）；③ 仅当 ② 通过，以 **Holm-Bonferroni** 控制 `+5mm` 与 `+15mm` 两块（按 $\alpha/2=0.025$ 与 $\alpha=0.05$ 步降）。严格控制全局 FWER $\le 0.05$ 且不牺牲 `+10mm` 主检验功效。

---

## 七、预算小时修正表与硬止损条件

| 阶段 | 内容与规模 | 简报原估 | 修正估值 | 说明 |
|---|---|---:|---:|---|
| B0 | CPU 源码改造 + 单测 + 预审 + **10 分钟 0mm 力预检** | 0h | **0.2h** | 含 pre-flight 力分布核验 |
| B1 | 1-seed `CBF-v2` 暖启动训练（**20k–25k 步**）+ 4 臂评测 `n=200`（含最多 2 轮止损预算） | 18.8h | **7.5h / 轮（最多 15h）** | 240k 暖启动无需 40k 步；25k 步约 2.6h + 评测 4.9h |
| B2 | 冻结奖励后补齐其余 4 个 `ps` 各 25k 步 | 18.0h | **10.5h** | $4 \times 2.6\text{h} \approx 10.4\text{h}$ |
| B3 | `+10mm` 独立新段确证（**建议 `n=350` 替代 `n=300`**，4 臂） | 7.3h | **8.6h** | `n=350` 把 $\Delta=0.055$ 功效拉到 ~80% |
| B4 | 跨偏移矩阵（`0mm` + `+5mm` + `+15mm` 各 `n=200`，**3 臂精简版**） | 14.7h | **11.0h** | 若 `Timer20` 已在 B3 排除，跨偏移用 3 臂省 25% 算力 |
| B5 | `sealed 81000-81199`（`n=200`，需用户批准且 B3 达标） | 4.9h | **4.9h** | 若 B3 未达 $\Delta \ge 0.065$ 冻结不启封 |
| **合计** | B0→B4（不含 B5） / 含 B5 | 54–64h | **37.8–45.3h / 50.2h** | 按单轮成功 vs 两轮计，比原规划省 ~14h |

**硬止损红线**：
1. B1 最多调 **2 轮**奖励/锚定超参；2 轮后单 seed 仍不满足（`Δsucc >= +0.06` 或 `hard_rec >= 0.40` 且 `ΔFTI < 0`），立即停止 `CBF-v2` 扩训（省下 B2–B5 共 35h+）。
2. B3 若主门 `Δsucc` 95% CI 下界 $\le 0$，**禁止启动 B4 与 B5**，如实归档负结果。
3. 严禁触碰 `79500–79599`；严禁未获批准动 `81000–81199`。

---

## 八、SG 18:10 跑完前（当前约 4 小时）CPU 立即并行清单（0 GPU、不碰 SG 正式数据）

按优先级排序，全部纯 CPU 可立即完成：
1. **[P0] 运行 `pg_episodes.jsonl` 零 GPU 因果判别脚本（第二节 3 步公式）**：
   算出 `ContactGate` vs `StallGate` vs `CBF_t0` 的 $\hat{N}_{\text{rem}}$、早/晚切相同前缀 2×2 不一致对、及 `ci=50` 组与 `[20,40)` 组的 `FTI_pre` / `Δz_base-cbf` 分层，彻底弄清 `baseline` 到底是在 `ci<15` 抓空分叉还是后期卡深（~20 分钟）。
2. **[P0] 扫描 `logs/` 与 `.hydra` 构建完整 §3 审计取证表**：
   提取 5 个 `seed` 所有 `[CBF]` 窗口的 `violation_rate`/`force_max`/`penalty_mean` 与 tensorboard `rollout/success_rate` 早期分叉点，形成可进论文/errata 的铁证 JSON（~15 分钟）。
3. **[P0] 编写并单元测试 `OEForcePenaltyWrapper` + `train_dsrl_cbf_v2.py`**：
   - 修复 `ActionChunkWrapper` 内层挂载、修复 `terminal_observation`（直接用 `_store_transition`）、修复 `reset_num_timesteps=False` 步数计数、去掉 `final_offline_step()`、加入 Critic-only Burn-in 与 KL/LR 锚定；
   - 写纯 CPU 数值单测：验证新 wrapper 读取的 `oe_sum_pegenv` 与 `EnvForceExtractor.read()["oe_sum_pegenv"]` 误差 `< 1e-10`（可用 mock sim 或静态单元断言；注意避免占用 GPU）、验证截断 Huber 惩罚在 `F=[0, 0.155, 5, 10, 25, 100]` 的精确输出。
4. **[P1] 预生成零重叠全新种子段注册表**：
   全库扫描所有历史 `.jsonl` 的 `ep_seed`，锁定 `763600–764599`（供 B1/B3/B4 使用）与现有占用段零碰撞，并写进待审脚本硬守卫。
5. **[P1] 起草 B0/B1 预注册文档 `PREREG_CBF_V2_PILOT.md` 与双口径分析脚本**：
   把新代码的 `PASS_TO_FREEZE` 预审材料准备齐全，做到 18:10 SG 出结果后 **10 分钟内即可发起 pre-flight 与正式分支执行**。

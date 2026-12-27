VERDICT: BLOCK

## Blocker

1. **Burn-in 在 `learn()` 前调用 `model.train()` 触发 `_logger` 未初始化崩溃**
   - **位置**：`train_cbf_v2_warm.py:181, 254, 343`；对照 `stable-baselines3/stable_baselines3/common/base_class.py:104, 272, 289, 320, 431-432`、`stable-baselines3/stable_baselines3/dsrl/dsrl.py:240, 340-346`
   - **触发路径**：`BaseAlgorithm._excluded_save_params()`（`base_class.py:320`）把 `"_logger"` 排除在 `.zip` 之外，且 `BaseAlgorithm.__init__` 仅声明类型注解 `_logger: Logger`（`base_class.py:104`）而未赋值；`self._logger` 只在 `BaseAlgorithm._setup_learn()`（`base_class.py:432`）中初始化。`execute_training()` 在 `DSRL.load()` 后尚未调用 `model.learn()`，就在 `train_cbf_v2_warm.py:181` 调 `run_critic_only_burnin()` -> `model.train()` -> `self._update_learning_rate(optimizers)`（`dsrl.py:240`）-> `self.logger.record("train/learning_rate", ...)`（`base_class.py:289`）-> `return self._logger`（`base_class.py:272`），立即抛出 `AttributeError: 'DSRL' object has no attribute '_logger'`（`dsrl.py:340-346` 同样访问 `self.logger`）。单测未测真实 `DSRL.load` + `model.train` 且 GPU smoke 未跑，故尚未暴露。
   - **最小修复**：在 `train_cbf_v2_warm.py` 的 `execute_training` 中调用 `run_critic_only_burnin` 之前初始化 logger（同时避免写回旧 baseline 目录，见 Major 1）：
     ```python
     from stable_baselines3.common.utils import configure_logger
     if not getattr(model, "_logger", None):
         model.set_logger(configure_logger(model.verbose, None, "SAC", reset_num_timesteps=False))
     ```

2. **`cfg/robomimic/dsrl_square.yaml` 默认 `env.n_envs=1`（非 `4`），违反 PREREG 并导致梯度步数与训练耗时放大 4 倍**
   - **位置**：`cfg/robomimic/dsrl_square.yaml:31`（`n_envs: 1`）；`train_cbf_v2_warm.py:36, 331, 337-340`；`PREREG_CBF_V2_B1.md:29, 32`；`cv2_core.py:61`
   - **触发路径**：`train_cbf_v2_warm.py:36` 直接加载 `dsrl_square.yaml`（无 CLI 覆盖 `env.n_envs=4`，不同于 `run_baseline_seed2.sh`），导致 `cfg.env.n_envs == 1`。正式模式下 `make_vec_env_fn` 只建 1 个 worker，`n_prefill_vec = 10000 // 1 = 10000`；更关键的是 `OffPolicyAlgorithm.collect_rollouts` 按 `train_freq=(1, "step")` 每收集 1 vec step 仅使 `num_timesteps += n_envs`（`+1` 而非 `+4`）并调用一次 `model.train(gradient_steps=20)`，使 `n_additional_sb3=25000` 实际执行 **25,000 × 20 = 500,000** 次 critic/actor 更新与 **250,000** 次 `critic_noise` 更新（而非预期的 6,250 × 20 = 125,000 / 62,500），不仅违背 PREREG 声称的 “4 envs 下 2500 vec steps / n_envs 用 4”，还将 ~3.3h 训练拉长约 4 倍（~12–13h），冲击 18h 轮次预算。
   - **最小修复**：在 `cv2_core.TRAIN_HYPER` 增加 `n_envs=4`（或在 `train_cbf_v2_warm.py:331, 337` 显式写死 `n_envs = 4`），并在 `PREREG_CBF_V2_B1.md` §3 将“n_envs 用 `dsrl_square.yaml` 的 `4`”修正为“显式锁定 `n_envs=4`（覆盖 `dsrl_square.yaml` 默认值 `1`）”，随后重跑并更新 §7 sha16 表。

---

## Major

1. **`DSRL.load()` 沿用原 baseline ckpt 的 `tensorboard_log` 路径，可能污染历史 baseline 日志目录**
   - **位置**：`train_cbf_v2_warm.py:254, 343`；对照 `cfg/robomimic/dsrl_square.yaml:7`、`train_dsrl.py:132`、`stable-baselines3/stable_baselines3/common/base_class.py:431-432`
   - **触发路径**：`ft_policy_240000_steps.zip` 内部保存了原训练的 `tensorboard_log`（`./logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1`）。若 `DSRL.load(..., tensorboard_log=...)` 不覆盖且 `_custom_logger=False`，`model.learn()` 会往该历史 baseline 目录写入新的 `SAC_*` TensorBoard 事件目录。
   - **最小修复**：在 `DSRL.load(...)` 显式传 `tensorboard_log=None`（或 `outdir`），并配合 Blocker 1 的 `model.set_logger(configure_logger(model.verbose, None, ...))`。

---

## Minor

1. **`eval_cbf_v2_b1.py` 与 `analyze_cbf_v2_b1.py` 未复核 `run_b1_formal.sh` 的 sha16**
   - **位置**：`eval_cbf_v2_b1.py:214-220`、`analyze_cbf_v2_b1.py:72-78`
   - **触发路径**：两处从 `meta["locked_sha16_map"]` 拷贝后仅重算并覆盖 `eval/core/analyze/wrapper/train` 5 个键，未重算 `run_sh`，若在训练后评测前修改 `run_b1_formal.sh` 不会被两者捕获。
   - **最小修复**：在两处的 `cur_map` 中补充 `cur_map["run_sh"] = sha16(os.path.join(HERE, "run_b1_formal.sh"))`。

2. **`eval_cbf_v2_b1.py` 断点续跑读盘未校验 `r.get("new_cbf_ckpt_sha16")`**
   - **位置**：`eval_cbf_v2_b1.py:286-296`（对比 `analyze_cbf_v2_b1.py:98`）
   - **触发路径**：续跑加载 `b1_episodes.jsonl` 已有行时检查了 `ep_seed`/`policy_seed`/`script_sha256_16`/`check_row_integrity`，未核对 `new_cbf_ckpt_sha16 == st_sum["ckpt_sha16"]`（虽后续 `analyze` 会拦截，但在 `eval` 续跑阶段即可早失败）。
   - **最小修复**：在 `eval_cbf_v2_b1.py:293` 旁增加 `assert r.get("new_cbf_ckpt_sha16") == st_sum["ckpt_sha16"]`。

3. **`ProgressPrinter` 首次 `_on_step` 触发一次立即打印且读到旧 `_current_progress_remaining`**
   - **位置**：`train_cbf_v2_warm.py:114, 117-122`；对照 `off_policy_algorithm.py:573-579`
   - **触发路径**：`self._last_print` 初值为 `0` 而 `num_timesteps` 从 `250000` 起步，故第 1 步即打印；且 `callback.on_step()` 在 `self._update_current_progress_remaining(...)` 之前调用，首条打印显示加载的旧 `_current_progress_remaining`。不影响训练正确性。
   - **最小修复**：可在 `ProgressPrinter._on_training_start()` 初始化 `self._last_print = self.num_timesteps`。

4. **CUDA 确定性开关下的反向算子尚未实机验证**
   - **位置**：`train_cbf_v2_warm.py:231`（`th.use_deterministic_algorithms(True)`）
   - **说明**：`eval`/`precheck` 仅推理而 `train` 有反向传播（`Adam`、`MSE`、`LayerNorm`、`DiffusionMLP`）。修复上述 Blocker 后必须在冻结前跑通 `train_cbf_v2_warm.py --smoke` 与 `eval_cbf_v2_b1.py --smoke` 以实测无非确定性 CUDA kernel 报错。

---

## A–E 逐项核查结论补充

- **A（4 元组 vs 5 元组接口）**：**通过**。`OEForcePenaltyWrapper` 继承 `gymnasium.Env`，外层是 `ActionChunkWrapper`（`env_utils.py:148-200`）期望内层 `step` 返回 4 元组、`reset(seed=..., options=...)` 返回单 `obs`；`ActionChunkWrapper` 对外返回 5 元组 `step` 与 2 元组 `reset(obs, {})` 且继承 `gymnasium.Env`，因此 `make_vec_env` 的 `_patch_env` 原样放行（不触发 `shimmy`），外层 `Monitor` 与 `SubprocVecEnv` 只交互 `ActionChunkWrapper`，`__getattr__` 含 `name == "env"` 防递归守卫且 `seed` 透传正常。
- **B（暖启动/预填/学习步数）**：除 Blocker 1（缺 `_logger`）与 Blocker 2（`n_envs=1` vs `4`）外，其余机制**通过**：`_sample_action(learning_starts=0)` 与 `_store_transition` 完全对齐 `DSRL`/`OffPolicyAlgorithm` 原生实现；`model.learn(total_timesteps=n_additional_sb3, reset_num_timesteps=False)` 会将目标设为 `num_timesteps + n_additional_sb3` 且因 `_last_obs` 非空不重复 reset env；`lr_schedule = lambda _p: ...` 被 `_update_learning_rate` 正常调用，`ent_coef="auto"`（对应 `dsrl_square.yaml` `ent_coef: -1`）及重置后的 `ent_coef_optimizer` 正常工作。
- **C（critic-only burn-in）**：除 Blocker 1（`model.train()` 依赖 `self.logger`）外，梯度路径**通过**：`dsrl.py:301-303` 先完成 `critic.optimizer.zero_grad()/backward()/step()`，随后 `actor_loss`（此时仅依赖 `critic_noise`）在 `dsrl.py:319` 反向累积到 `critic_noise`，接着 `dsrl.py:333-335` 在 `critic_noise.optimizer.step()` 前先调用 `zero_grad()` 清零；`ent_coef_optimizer` 每次也先 `zero_grad()`；循环仅存 `.item()` 无计算图泄漏。
- **D（预检与占位符替换闭环）**：在机械替换 `__PEN_JSON_SHA16__`（16 位 hex，保留两侧反引号）与 `__PEN_PARAMS_LINE__`（按 `b1_penalty_frozen.json["selected_penalty"]` 原浮点值格式 `F_TH=..., DELTA=..., BETA=..., PEN_CAP=...`）后，与 `train_cbf_v2_warm.py:294-302` 及 `verify_freeze_ready.py:66-76` 的全部断言（含 `TRAIN_HYPER` 字符串 `10000`/`1500`/`25000`/`0.0001`/`0.0003`/`256`）精确兼容。**注意**：因须修改 `train_cbf_v2_warm.py`（及若同步更新 `PREREG` 文字/超参），改动后必须重算 `PREREG_CBF_V2_B1.md` §7 的 sha16 表、先跑 GPU `--smoke`（`train --smoke` + `eval --smoke`）与 `precheck_baseline_force.py`，再替换两个 `__PEN_*` 占位符并运行 `verify_freeze_ready.py` 正式模式通过后方可执行 `chmod 444` 冻结。
- **E（评测与分析闭环）**：**通过**。`eval` 导入 `CKPTS_BASE` 无危险顶层副作用（`OmegaConf.register_new_resolver(..., replace=True)`）；`base_policy` 共享 `is` 断言、`EpisodeRNGSync`、`Route_v2` 的 `switch_ci`/`n_cbf_chunks`/`traj_payload` I=0、`check_row_integrity`、`ensure_clean_tail` 断点续跑、`analyze` 的 `CBF_v2_t0` 优先 + `tested_in_sequence` 门控、bootstrap 维度 `(10000, n)` 与 `(10000, max(n_easy,1))`、7 个强制元字段、`B1_REPORT.md` 格式化（对可能为 `None` 的字段未带浮点格式符）及 `run_b1_formal.sh` 退出码/STAGE 控制均严密自洽。

# 评估协议审计（evaluation_protocol_audit.md）

日期：2026-12-02 ｜ 只读代码与日志审计 ｜ 路径相对 `/data/coding/dsrl`

## 结论速览

| # | 问题 | 结论 | 判定 |
|---|---|---|---|
| 1 | `n_eval_envs=25` 与实际 episode 数的关系 | 25 个并行 eval 环境 × 8 轮 = 每次 eval 200 episodes | ✅ 已验证 |
| 2 | 每次评估是否确为 200 episodes | 是。success_rate 分母恒为 200（所有日志值均为 1/200=0.005 的倍数） | ✅ 已验证 |
| 3 | 25 个 eval envs 的 seed 如何设置 | `train_dsrl.py:155` `eval_env.seed(cfg.seed + num_env + 1)` 登记了 seed，但**实际未生效**（见 F1） | ⚠️ 已验证机制，存在 bug |
| 4 | reset 是否显式传 seed/options | 是：VecEnv 把登记的 seed 作为 `env.reset(seed=..., options={})` 顶层参数传入（`subproc_vec_env.py:44-46`），但 options 恒为 `{}` | ✅ 已验证 |
| 5 | 同一 eval 内是否重复使用相同初始状态 | 不重复：np.random 持续前进 + done 后 auto-reset，200 episodes 初始状态互不相同（机制层面） | ✅ 已验证（机制） |
| 6 | baseline 与 fixed_force_penalty 是否共用相同初始状态 | **不成立**：seed 在 wrapper 层被静默丢弃，两方法的 eval 初始状态集合各自随机、不可复现 | ❌ 不成立 |
| 7 | 是否保存 per-episode success / length / initial-state hash | **均未保存** | `not_logged` |

## 证据链

### eval 的实现与 episode 计数

- eval 不由 SB3 `EvalCallback` 执行（代码中无引用），而是自定义 `LoggingCallback`（`utils.py:31-161`），在 `train_dsrl.py:157-170`（cbf: `:159-172`）实例化。
- 触发间隔：`utils.py:107` `if self.n_calls % self.eval_freq == 0`，`eval_freq = cfg.eval_interval = 4000`（n_calls 单位，`cfg/robomimic/dsrl_square.yaml:28`）→ n_envs=4 下每 16000 num_timesteps / 64000 底层步一次 eval。
- 训练开始前还有一次手动 eval：`train_dsrl.py:172`，即日志中 `timesteps=0` 的 eval 点。
- episode 数：`train_dsrl.py:159` `eval_episodes = int(cfg.num_evals / num_env_eval) = int(200/25) = 8`（`dsrl_square.yaml:29`）；`utils.py:120` `for i in range(self.eval_episodes)` 共 8 轮；每轮对 25 个 env 取均值（`utils.py:137`），再对 8 轮取均值（`utils.py:140`）→ **分母恒为 200**。
- 日志中 `eval episode N at timestep M` 的 N 是轮次索引 0–7（`utils.py:139`），不是 episode 编号。审计脚本已验证：10 个正式 run 的**每一** eval 块都恰好有 8 行 episode 日志（audit_build.py 输出 `rounds=8`）。
- 细节（minor）：SubprocVecEnv worker 在 done 时自动 reset（`subproc_vec_env.py:39-42`），成功 episode 提前终止后同轮内开始新 episode，故 reward 均值的分母 `total_ep`（`utils.py:134`）可能 >200；success_rate 分不受影响。
- 成功判定：`utils.py:135` 附近按 chunk reward 阈值 `reward > -rew_offset` 判定（见 source_refs/logging_callback_utils_py.txt）。

### seed 链路与被丢弃的环节（发现 F1）

1. `train_dsrl.py:155`：`eval_env.seed(cfg.seed + num_env + 1)`（train env `:77` 同理）。
2. VecEnv 仅登记：`base_vec_env.py:308` `self._seeds = [seed + idx ...]`，docstring 明确"only be passed at the next reset"（`:296-297`），用后清空（`subproc_vec_env.py:147-149`）。
3. worker 实际调用：`subproc_vec_env.py:44-46` `env.reset(seed=data[0], options=...)`——seed 在**顶层参数**，options 恒为 `{}`。
4. wrapper 链：`ActionChunkWrapper.reset(seed, options)`（`env_utils.py:156-159`）→ `ObservationWrapperRobomimic.reset(**kwargs)`（`env_utils.py:73-77`）**只读 `options.get("seed")`，忽略顶层 `seed` 关键字** → `np.random.seed(seed)` 从未执行。**seed 在此被静默丢弃（已验证）**。
5. 初始位姿由 robosuite 的 placement sampler 用全局 `np.random` 采样（`robosuite/utils/placement_samplers.py:167,183,196`）。
6. SubprocVecEnv 默认 forkserver（`subproc_vec_env.py:108-113`），子进程不继承主进程 `np.random.seed(cfg.seed)`（`train_dsrl.py:46-48`）的状态，各子进程以 OS 熵独立初始化。

推论（均为机制层面结论）：

- 25 个 eval envs 各自独立随机、互不相同 ✅
- 同一 eval 内 200 episodes 初始状态互不重复 ✅
- 不同 eval 时间点（72004 vs 968004 …）初始状态集合不同 ✅
- **同 seed 编号的 baseline 与 fixed_force_penalty 两次 eval 面对的初始状态集合不同且不对应** ❌（"已验证不成立"）
- 附注：train env 同样未生效（同一 bug）。

### eval 记录了什么 / 没记录什么

已记录（`utils.py:139,145`）：

- 每轮一行 `eval episode {i} at timestep {counter}`；
- 每次 eval 一行 `eval success_rate=..., reward=..., timesteps=...`（success=200分母均值，reward=完成 episode 的平均累计 chunk reward）。

未记录（`not_logged`）：

- per-episode success 明细（只保留每轮 25 env 的均值）；
- episode length；
- 初始状态 hash / 任何初始状态标识；
- baseline run 训练日志中**无任何接触力数据**；fixed_force_penalty run 有 `[CBF]` 计数行（`cbf_reward_wrapper.py:63` 每 20000 chunk 步一行，各子进程独立计数），含 violation_rate / force_mean / force_max / total_violations，但力仅在 chunk 边界采样一次（`cbf_reward_wrapper.py:45-48`）。

### 附带发现（与评估协议相关）

- **F3**：`cbf_reward_wrapper.py:8` docstring 声称"不改变 reward 逻辑"，但 `:54-55` 确实把 penalty 加入 reward——文档与行为不一致。
- **F4**：CBF wrapper 同时包在 eval env 上（`train_dsrl_cbf.py:153-157` 与 train 共用 make_env），故 fixed_force_penalty run 的 eval reward 含 penalty 项，且 eval 子进程也产生 `[CBF]` 日志；极端情况下 penalty 可能把成功 chunk 的 reward 压到阈值以下、干扰成功判定（边缘情况，未量化验证）。

## 对主表分析的直接含义

1. 每次 eval 的 success_rate 是 200 个**各不相同**初始状态上的均值，可作为独立点估计使用；其 Monte Carlo 标准误约 √(p(1−p)/200)（p≈0.85 时约 ±0.025）。
2. **不存在配对初始状态**，因此不能用"同一初始状态集合上的配对差值"做配对 bootstrap；只能做 seed 级配对（同 seed 号的 baseline 与 ffp 差值），且该配对同样受独立 eval 噪声影响。
3. per-episode 数据缺失，无法从现有日志做 episode 级 bootstrap 或初始状态分层分析。

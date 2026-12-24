# 步数单位审计（step_unit_audit.md）

日期：2026-12-02 ｜ 范围：只读代码与日志审计 ｜ 所有路径相对 `/data/coding/dsrl`

## 1. 四种"步数"的精确定义与代码证据

| 名称 | 定义 | 证据（文件:行号） |
|---|---|---|
| **n_calls**（callback 调用次数） | SB3 callback 每经一次 vec-env collect step 自增 1，是本系统最基础的计数 | `stable-baselines3/stable_baselines3/common/callbacks.py:111`（`BaseCallback._on_step` 同步）、`callbacks.py:311`（`self.n_calls % self.save_freq == 0`） |
| **SB3 num_timesteps** | 每次 collect step 加 `env.num_envs`（本实验=4） | `stable-baselines3/stable_baselines3/common/off_policy_algorithm.py:562`（`self.num_timesteps += env.num_envs`）；训练终止条件 `off_policy_algorithm.py:327`（`while self.num_timesteps < total_timesteps`） |
| **Logging 步数**（日志中 eval 行的 `timesteps=`） | 自定义计数器 `LoggingCallback.total_timesteps`：`utils.py:59` 初始化 0；`utils.py:77` 每 n_call 加 `action_chunk * model.n_envs = 4*4=16`；`utils.py:160-161` + `train_dsrl.py:181` 设 init 偏移 `init_rollout_steps * num_env = 2001*4 = 8004`。即 **counter = 8004 + 16 × n_calls** | `utils.py:59,77,139,145,160-161`；`train_dsrl.py:181` |
| **底层 env 步**（robosuite 真实仿真的物理步，训练环境合计） | 每次 collect step 各 env 展开 `act_steps=4` 个底层步：`n_envs × act_steps = 16` 每 n_call；init rollout 实际消耗 `2001 × 4 × 4 = 32004` 底层步 | `env_utils.py:156-175`（ActionChunkWrapper）、`cfg/robomimic/dsrl_square.yaml:24`（act_steps=4）、`train_dsrl.py:60`（MAX_STEPS=400/4=100） |

换算（n_envs=4，act_steps=4，init_rollout_steps=2001）：

```
num_timesteps = 4 × n_calls
counter(Logging) = 8004 + 16 × n_calls = 8004 + 4 × num_timesteps
底层 env 步（不含 init rollout） = 16 × n_calls = 4 × num_timesteps
底层 env 步（含 init rollout 实际消耗） = 32004 + 4 × num_timesteps
```

**审计发现 F2**：`train_dsrl.py:181` 的 init 偏移只记了 `2001 × 4 = 8004`，漏乘 `act_steps`，比实际 init rollout 消耗（32004）少 24000 底层步。因此 Logging counter 相对"真实底层步（含 init）"系统性低估 24000。该偏差对全部 10 个 run 一致，不影响相互比较，但对外报告"底层步数"时应说明口径。

## 2. checkpoint 文件名与触发单位

- 触发：按 **n_calls** 计数（`callbacks.py:311`），`save_model_interval` 即 `save_freq`（n_calls 单位）。
- 文件名数字：写入时的 **num_timesteps**（`callbacks.py:308`）。
- seed2~5（save_model_interval=20000）：每 20000 n_calls 保存，文件名 `ft_policy_{80000·k}_steps.zip`（k=1..4），终点 `final.zip` 由 `train_dsrl.py:192` / `train_dsrl_cbf.py:194` 在 learn 结束后显式保存（num_timesteps=340000）。
- seed1（save_model_interval=5000）：每 5000 n_calls 保存，文件名 `ft_policy_{20000·k}_steps.zip`。

换算锚点：

| checkpoint | num_timesteps | n_calls | 底层步（不含init） | Logging counter 对应值 | 常用称呼 |
|---|---|---|---|---|---|
| ft_policy_80000_steps.zip | 80000 | 20000 | 320000 | 328004 | 32万 |
| ft_policy_160000_steps.zip | 160000 | 40000 | 640000 | 648004 | 64万 |
| **ft_policy_240000_steps.zip** | **240000** | **60000** | **960000** | **968004** | **96万** |
| ft_policy_320000_steps.zip | 320000 | 80000 | 1280000 | 1288004 | 128万 |
| final.zip（seed2~5） | 340000 | 85000 | 1360000 | 1368004 | 136万 |
| —（最后 eval 点） | 336000 | 84000 | 1344000 | **1352004** | 135.2万 |

日志实证：eval 行 `timesteps=72004`（=8004+4000×16）与 `timesteps=1352004`（=8004+84000×16）在所有正式日志中出现，与上表一致。

## 3. 截图中各"步数"说法对应的单位

| 截图/手册说法 | 对应单位 | 对应 num_timesteps | 说明 |
|---|---|---|---|
| "96 万步" | 底层 env 步（不含 init），= checkpoint `ft_policy_240000` | 240000 | 日志中该点的 eval 行 `timesteps=968004`（Logging counter 口径） |
| "101 万步" | seed1 fixed_force_penalty 的训练终点底层步 = 252800×4 = 1,011,200 | 252800 | SB3 统计表实证（logs/square_cbf_2026-11-20.log 尾部 `total_timesteps=252800`）；**该 run 最后 eval 只到 968004 counter（96万节点）** |
| "135.2 万步" | 全部 run 在 num_timesteps=336000 处的 eval 点，counter=1352004 | 336000 | 是 seed2~5 训练终点（340000）前的最后一次 eval |
| "136 万步" | seed2~5 训练终点 final.zip = 340000×4 = 1,360,000 | 340000 | final.zip 本身无同步 eval 行；最后 eval 为 135.2 万节点 |
| "140 万步"（新发现） | seed1 baseline 实际终点 = 350000×4 = 1,400,000 | 350000 | square_1m_backup.log 尾部 `total_timesteps=350000`，**比 seed2~5 多 10000（4万底层步）**，见 audit_summary.md |

## 4. 与旧"乘4"经验换算的关系

旧换算"SB3步×4=底层步"在本审计中**有代码依据**（num_timesteps 每 collect step 加 n_envs=4；每 collect step 展开 act_steps=4 底层步），即 num_timesteps × act_steps(=4) = 底层步，成立。但 Logging counter 与底层步之间不是简单乘 4，而是 `counter = 8004 + 底层步`（且 init 部分少记 24000，见 F2）。本审计所有换算均从代码验证，未沿用经验公式。

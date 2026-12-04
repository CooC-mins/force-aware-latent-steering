# DSRL Square 多 Seed 训练操作手册（5-seed 版）

日期：2026-11-22 ｜ 代码包：`dsrl_multiseed_pack.tar.gz`（24MB，位于 `/data/coding/`）

---

## 1. 实验设计

**目标**：baseline 与 CBF 各 5 seed（1~5），产出均值±std 主表。

seed=1 已完成（本机历史数据），**需新跑 8 个任务，每台主机 1 个**：

| 任务 | 启动脚本 | 配置 | seed |
|---|---|---|---|
| A | `run_baseline_seed2.sh` | DSRL baseline | 2 |
| B | `run_baseline_seed3.sh` | DSRL baseline | 3 |
| C | `run_baseline_seed4.sh` | DSRL baseline | 4 |
| D | `run_baseline_seed5.sh` | DSRL baseline | 5 |
| E | `run_cbf_seed2.sh` | DSRL + CBF | 2 |
| F | `run_cbf_seed3.sh` | DSRL + CBF | 3 |
| G | `run_cbf_seed4.sh` | DSRL + CBF | 4 |
| H | `run_cbf_seed5.sh` | DSRL + CBF | 5 |

**训练与评估配置和 seed=1 历史实验一致**：Square / dsrl_na / act_steps=4 / `env.n_envs=4` / `env.n_eval_envs=25` / CBF 仅 alpha=0.001、F_max=400 / `use_wandb=False`。
每次评估总数均为 200 episodes：25 个并行环境各跑 8 轮，不是只评估 8 episodes。
唯一实验变量是 `seed=N`。除 seed 外的任何训练或评估改动都会破坏可比性。

seed=2~5 的 `save_model_interval` 参数统一为 20000；seed=1 历史实验为 5000。当前 `CheckpointCallback` 未按环境数换算调用次数，因此在 `n_envs=4` 时，实际分别每 80000 和 20000 SB3 步保存一次。该差异只影响磁盘快照密度，不改变训练动力学或评估协议。

**统一训练终点**：340000 SB3 步 = **136 万底层步**，到点自动保存 `checkpoint/final.zip` 并退出，无需人工盯停。

## 2. 代码包改动清单（相对原训练）

| 改动 | 文件 | 说明 |
|---|---|---|
| 训练终点可控 | `train_dsrl.py`、`train_dsrl_cbf.py` | `total_timesteps` 读环境变量 `MAX_SB3_STEPS`（默认 20000000，启动脚本已设为 340000） |
| CBF violation 计数日志 | `cbf_reward_wrapper.py` | 每 20000 step 打印一行 `[CBF] violation_rate=... force_mean=...`，**只记录，不改 reward 逻辑**，不影响训练动力学 |
| DSRL.load 修复 | `stable-baselines3/.../dsrl/dsrl.py` | 允许 `diffusion_act_dim=None`，此前 load 必失败（仅影响加载，不影响训练） |
| 8 个启动脚本 | `run_{baseline,cbf}_seed{2..5}.sh` | 见 §4 |

## 3. 主机准备

1. 租 8 台主机，**使用与本机相同的镜像**（conda 环境名 `dsrl`，python 3.10，含 robosuite/robomimic/mujoco 等）。
2. 上传代码包并解压（建议放 `/data/coding/`）：
   ```bash
   mkdir -p /data/coding && cd /data/coding
   tar -xzf dsrl_multiseed_pack.tar.gz
   cd dsrl && mkdir -p logs
   ```
3. 检查关键文件存在：
   ```bash
   ls dppo/log/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt
   ls dppo/log/robomimic/square/normalization.npz
   ls run_cbf_seed2.sh
   ```
4. 若 conda python 路径不是 `/data/miniconda/envs/dsrl/bin/python`，启动时用环境变量覆盖：
   ```bash
   PYTHON=/你的路径/python bash run_cbf_seed2.sh
   ```

## 4. 启动（每台主机）

```bash
cd /data/coding/dsrl
tmux new -s train          # 开 tmux，防止 SSH 断开杀死训练
bash run_cbf_seed2.sh      # 按 §1 任务表选择本机的脚本，只跑一个
# 脱离 tmux：Ctrl+B 再按 D
```

**启动后正常时间线**（不要误判为卡死）：

| 时间 | 日志表现 |
|---|---|
| ~1 分钟 | `Loaded base policy weights from ...` |
| 1~5 分钟 | robosuite 警告刷屏、`Using cuda device`、模型构建 |
| 其后 ~15 分钟 | 初始 eval：`eval episode 0..199 at timestep 0`（200  episodes，属正常，勿中断） |
| 其后 | `eval success_rate≈0.51, timesteps=0`，随后进入正式训练 |

**启动检查**：
```bash
tail -20 logs/multiseed_cbf_seed2.log   # 按任务换文件名
```

## 5. 训练中监控

```bash
# eval 曲线（当前 n_envs=4 下每 16000 SB3 步 = 64000 底层步一个点，200 episodes）
grep "eval success" logs/multiseed_cbf_seed2.log | tail -5

# CBF 惩罚触发统计（仅 CBF 任务有，每 20000 步一行）
grep "\[CBF\]" logs/multiseed_cbf_seed2.log | tail -5

# 训练状态
tail -30 logs/multiseed_cbf_seed2.log
```

- 正常速度参考：本机 seed1 约 2.5 SB3 步/s → 全程约 30~40 小时。
- 当前设置下每 80000 SB3 步自动保存到 `logs/robomimic-dsrl/<run名>/checkpoint/`（每个约 456MB，全程 4 个中间 checkpoint + final，约 2.2GB）。
- 初始阶段 success 在 0.5 附近、几百 k 步内可能下降到 0.2~0.4 再回升，与 seed1 曲线形态一致，属正常。

## 6. 完成判据

同时满足：
1. 训练进程自动退出（`tmux attach -t train` 看到 shell 提示符）；
2. 日志末尾有最终保存，且存在 `final.zip`：
   ```bash
   find logs/robomimic-dsrl -name "final.zip"
   ```
3. 最后一条 eval 的 `timesteps` 接近 136 万（≥1350000）。

## 7. 数据回传

**最小集（推荐）**：训练日志 + final.zip，每任务约 460MB。

```bash
# 在每台远程主机上执行（示例，按任务改 seed/路径）：
RUN_DIR=$(find logs/robomimic-dsrl -name "final.zip" | head -1 | xargs dirname)
scp logs/multiseed_cbf_seed2.log 本机:/data/coding/dsrl/logs/
scp "$RUN_DIR/final.zip" 本机:/data/coding/dsrl/logs/multiseed_final/cbf_seed2_final.zip
```

回本机后的目录约定：
```
logs/multiseed_cbf_seed2.log          # 训练日志（含 eval 曲线 + CBF 计数）
logs/multiseed_final/cbf_seed2_final.zip
...（8 个任务同构）
```

中间 checkpoint（约 1.7GB/任务）默认不传；如需保留请另行说明。

## 8. 回本机后的汇总（由我执行，你只需把数据传回来）

1. 从 8 份日志提取 eval 曲线，与 seed1 已有曲线合并；
2. 对 8 个 final checkpoint 各跑 200ep 安全 eval（复用 `eval_safety_compare.py` 批量扩展），得 success + 接触力 + violation；
3. 产出 5-seed 均值±std 主表。

**对比口径（重要）**：CBF seed1 历史数据只训到 101 万底层步。主表统一取 **96 万底层步节点**的 eval 值（所有 run 都有该节点），保证同训练预算公平对比；136 万步终值另列 4-seed（seed2~5）子表。

## 9. 故障排查

| 现象 | 处理 |
|---|---|
| `python: command not found` / 路径不存在 | 用 `PYTHON=... bash run_xxx.sh` 指定解释器 |
| hydra `Missing config` 类报错 | 确认在 `/data/coding/dsrl` 下执行脚本；确认 `cfg/robomimic/dsrl_square.yaml` 存在 |
| 训练中崩溃 / 主机重启 | **从头重跑该任务**（不保存 replay buffer，且已验证空 buffer 续训会崩，不要尝试续训） |
| 磁盘不足 | 删除中间 `ft_policy_*_steps.zip`，保留 final.zip 与日志 |
| 初始 eval 跑了 15 分钟没动静 | 正常，见 §4 时间线 |
| wandb 相关报错 | 启动脚本已 `use_wandb=False`，正常不应出现；检查是否误改了脚本 |

## 10. 成本与排期

- 8 任务 × 30~40h × 1.38 元/h ≈ **330~440 元**
- 8 机并行：墙钟 **30~40 小时** 全部完成
- 建议：先启动 1 台（如任务 E），确认 §4 时间线全部符合后再开其余 7 台

## 11. 注意事项

- 本机曾用 `run_cbf_seed2.sh` 做冒烟测试，残留日志已改名为 `logs/smoke_cbf_seed2.log`，不影响正式实验。
- 本机已于 2026-11-22 23:12 切换为双路执行，当前调度见 §12；不要再启动旧串行脚本，避免重复任务。
- 各主机不要修改任何 yaml / 脚本参数；如需改动请先回本机讨论，保证 5-seed 可比性。

---

## 12. 本机双路调度（2026-11-22 23:12 切换）

为利用空闲 GPU/CPU，本机改为两路独立训练，训练超参数、预算和评估协议不变：

| lane | 任务 | tmux | 控制日志 |
|---|---|---|---|
| A | 接续当前 baseline seed2，完成后依次跑 baseline seed3~5 | `multiseed_a` | `logs/multiseed_lane_a.log` |
| B | 依次跑 CBF seed2~5 | `multiseed_b` | `logs/multiseed_lane_b.log` |

调度脚本：`run_multiseed_dual.sh`。旧 `run_multiseed_serial.sh` 仅保留历史用途，其调度进程已暂停，避免重复启动任务；当前 baseline seed2 训练进程未中断。

两路各自通过“启动前 final 文件快照 + 新 final 唯一识别”定位本次模型，再执行相同的 ZIP 校验、SHA-256 清单和安全清理，避免并发任务互相误删。

切换后先进行约 2 小时双路实测，比较两条任务日志中的 fps、系统负载与 eval 耗时，再决定是否保持双路。

---

## 13. 双路 v2 调度修正（2026-11-24 23:04）

CBF seed2 已正常完成（最终 eval=0.910），但旧双路脚本的“新 final 文件快照”会把另一路在任务期间生成的 final 也算入，导致 Lane B 安全检查停止。CBF2 模型已手动通过 ZIP/SHA-256 校验并完成安全清理，训练结果未丢失。

现改用 `run_multiseed_dual_v2.sh`：按各任务启动 marker 之后最早创建的 Hydra 配置确定自己的 run，再定位 final，不再统计其它并发任务的 final。已用并发配置模拟测试。

| 新 lane | 任务 | tmux | 控制日志 |
|---|---|---|---|
| A2 | 接续当前 baseline seed3，之后 baseline seed4~5 | `multiseed_a2` | `logs/multiseed_lane_a2.log` |
| B2 | CBF seed3~5 | `multiseed_b2` | `logs/multiseed_lane_b2.log` |

当前 baseline seed3 未中断。旧 Lane A 调度器已暂停，待 A2 完成 baseline3 的校验清理后自动终止旧调度器并接续后续任务。旧 `multiseed_a` 不要手动恢复，避免重复任务。

---

## 14. Pod 重建后的双路重启（2026-11-26 23:26）

2026-11-25 03:10 前后宿主 Pod 重建（hostname 变更），baseline seed3（已至 648004 底层步，eval=0.840）与 CBF seed3（已至 136004 底层步）同时被 kill；11-26 12:30 的重启尝试也在启动约 1 分钟后随 Pod 再次重建而夭折。两次中断均无代码报错，属宿主层 kill。按 §9 规则不续训，全部从头重跑。

| lane | 任务 | tmux | 控制日志 |
|---|---|---|---|
| A3 | baseline seed3→4→5（从头） | `multiseed_a3` | `logs/multiseed_lane_a4.log` |
| B3 | CBF seed3→4→5（从头） | `multiseed_b3` | `logs/multiseed_lane_b3.log` |

均通过 `run_multiseed_dual_v2.sh`（`a3` / `b2` 模式）启动。已完成的 baseline seed2、CBF seed2 的 final.zip 不受影响。baseline3 残留的旧 checkpoint（`ft_policy_80000/160000`，位于 `robomimic_square_dsrl_2026-11-24_06-27-19_3`）不可续训，仅作存档。

---

## 15. 看门狗自动恢复（2026-11-26 23:52 上线）

`watchdog.sh` 常驻 tmux 会话 `watchdog`，每 60s 检查 `multiseed_a3`/`multiseed_b3` 会话；若 lane 死亡且仍有未完成 seed，30s 缓冲后幂等重启，**只跑未完成的 seed**（完成判据同 §6：final.zip + config seed + 训练日志文件名三者联合判定，可区分同 seed 的 baseline/CBF）。

- 重启命令：`setsid nohup bash watchdog.sh >/dev/null 2>&1 < /dev/null &` 或 `tmux new -s watchdog -d 'bash watchdog.sh'`
- 状态：`logs/watchdog_status.log`（事件）、`logs/watchdog_heartbeat.ts`（心跳）
- 被杀后重启 watchdog 请间隔 ≥60s（孤儿 sleep 会短暂持有 flock 单实例锁）
- **已通过 kill -9 实弹演练**：lane B 被杀后 45s 内完成检测+重启，剩余 seed 判定正确
- **能力边界**：只覆盖 Pod 存活下的进程死亡（崩溃/OOM/误杀）；**Pod 整体重建时 watchdog 同归于尽，无法自动恢复**，重建后需人工执行上面重启命令（训练 lane 也会被 watchdog 一起拉起，只需重启 watchdog 即可）
- 注意：watchdog 自动重启的 lane，控制日志改写入 `logs/multiseed_lane_{a,b}_auto.log`（tee -a 追加）
- `run_multiseed_dual_v2.sh` 的 `a3`/`b2` 模式现支持可选 seed 列表参数（默认 3 4 5），供 watchdog 按需重跑

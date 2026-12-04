# Steering M0 实现审查报告（2026-12-04）

分支：`steering-mvp`（commit `212f911`，基线 `8e5825a`）。范围：仅最小实现 + 单测 + 极短冒烟；**未启动任何正式训练**。

## 1. 文件与最小 diff

全部为新文件（**7 个文件，+666 行，零修改**）——`dppo/` 与 `stable-baselines3/` 两个 fork 均未触碰：

| 文件 | 作用 |
|---|---|
| `steering/residual.py` | `ResidualSteering`：obs 条件 MLP（23→128→128→28）或无条件参数两种 mode；末层零初始化；trust-region L2 投影（映射的一部分，恒生效）；记录投影前后范数、截断率、饱和率（批级 + 累计） |
| `steering/wrapper.py` | `SteeringNoiseWrapper`：接口与 `DPPOBasePolicyWrapper` 一致；构造时冻结预训练 `DiffusionEval` 全部参数；Δ 只加在 DDIM 初始噪声上；缓存 last_obs/last_base_noise/last_delta 供训练配对 |
| `steering/cost_critic.py` | `CostCritic`（(23+28)→256→256→1 回归头，噪声空间成本）+ `AdaptiveLagrangian`（对偶上升 λ←max(0, λ+lr·(实测−target))，带历史记录） |
| `steering/train_m0.py` | 最小闭环：rollout（ForceReader obj×peg 口径标签）→ cost critic MSE → steering 更新（loss = λ·C(obs,ε+Δ) − Q_task(obs,ε+Δ)，Q_task = checkpoint 冻结 critic_noise 双 Q min）→ λ 对偶更新 → jsonl 日志 |
| `steering/smoke_m0.py` | 冒烟入口（hydra CLI override：m0.episodes/m0.device/...） |
| `tests/run_steering_m0_tests.py` | 5 项单测（零 pytest 依赖） |
| `steering/__init__.py` | 设计红线说明 |

**是否真在噪声空间 steering（而非变相 action filter）**：是。证据链：
- `DSRL.predict_diffused`（fork 内未改）把 SAC actor 输出 reshape 成 (B,4,7) 噪声后调用 `self.diffusion_policy(obs, noise, return_numpy=False)`；我们仅替换该句柄为 `SteeringNoiseWrapper`，Δ 在进入 `DiffusionEval.forward` 前加到 `cond["noise_action"]`（即 DDIM 初始噪声 x_T，diffusion.py L284–287 controllable_noise 分支）；
- rollout 的 `env.step()` 输入 = 扩散采样器输出（reshape (4,7)），全程无按力触发的动作修改（无 threshold/freeze 逻辑，不同于 gate1_filters）；
- trust-region projection 作用在 28 维噪声向量上，非动作裁剪。

## 2. 单测结果（tests/run_steering_m0_tests.py，CPU，74s）

```
[PASS] test_zero_residual_matches_base            Δ=0 时与原策略输出逐位一致（torch.equal，真实 DiffusionEval，B=2）
[PASS] test_injection_shape_dtype                 Δ shape (B,28) float32；注入位置 noise_action = base_noise + reshape(Δ) 精确成立；wrapper 缓存 shape 正确
[PASS] test_trust_region_projection               大范数 Δ（~10）投影到 0.25 边界、方向保持（cos≈1）、trunc/sat=1；小范数行不被投影（trunc=0）
[PASS] test_optimizer_updates_only_steering_critic 优化器两步后 DP state_dict 逐位不变；steering/cost critic 参数确实更新
[PASS] test_log_fields_and_reproducibility        日志字段齐全（episode + update 记录）；两次独立运行 jsonl 逐字节一致
ALL PASS: 5/5
```

## 3. 冒烟（GPU cuda:0，3 episodes，seeds 50000~50002，无偏移默认条件）

- 无崩溃、全部指标有限、日志正确（`logs/steering_m0_smoke.jsonl`，含 run_header/episode×3/update×2）；
- 3 eps 均 success_native=1（冒烟只验证机制，不构成任何科学结论）；
- cost critic loss=0.181（有限）；steering loss=−2.136（有限）；λ 1.0→0.9503（实测成本均值 0.029 < target 5.0，对偶下降符合设计）；
- residual 统计生效：更新后 norm_pre_mean=0.524（trust_region=0.5），批内截断率 0.877、累计截断率 0.047；
- **Throughput**：rollout 8.9 s/ep（含逐底层步 ForceReader 读取），总墙钟 34.9 s（含 env 创建与模型加载）；
- **显存**：torch.cuda.max_memory_allocated = **0.64 GiB**（V100-32G 上占用极小，瓶颈是 CPU 物理仿真）。

## 4. 候选训练规模的 GPU 小时与费用估算

rollout 是唯一瓶颈（8.9 s/ep = 400 底层步；更新阶段为两个小 MLP 前向，毫秒级）。1 GPU-hour ≈ 404 episodes ≈ 161.6k 底层步。

| 候选规模 | episodes | 底层步 | GPU-hours（实测 8.9s/ep） |
|---|---|---|---|
| pilot（单 seed）：20 iter × 50 ep/iter | 1000 | 400k | ≈ 2.5 h |
| pilot（单 seed）：对齐原 DSRL 微调 960k 步 | 2400 | 960k | ≈ 5.9 h |
| 正式（5 seeds × 960k 步） | 12000 | 4.8M | ≈ 29.7 h |

费用 = GPU-hours × 平台单价（估算示例：若按典型 V100 按需 $0.8~2.5/h，pilot ≈ $2~15，正式 ≈ $24~74；**单价为假设占位，实际以平台为准**）。显存 0.64 GiB 说明单卡可同时挂多个并行 env 实例进一步提速。

## 5. 建议 pilot 超参与停止条件（待批准后生效）

**超参（pilot 初值，均可扫）**：
- trust_region：0.5 为初值，建议扫 {0.25, 0.5, 1.0}（噪声动作量程 ±1.5，SAC action_magnitude）；
- cost_target：初值 5.0N（对齐 Gate 1 低阈值档设计轴）；更原则性的做法 = 用 baseline +10mm 校准 chunk 级 oe_ms 标签分布取中位数（pilot 前先跑一次 calibration）；
- steering_lr=3e-4、critic_lr=3e-4、lam_lr=0.01（冒烟值）；iter 结构 = 50 ep 采集 + 200 critic 更新 + 100 steering 更新；
- eval 协议沿用正式口径：seeds 50000 起配对、ignore_done、100 chunks、ForceReader obj×peg 指标。

**停止条件（pilot 层）**：
- λ 发散（λ > 100 或单调增长 >10 个 iter）→ 约束不可满足或 target 不当，停止并报告；
- residual 累计饱和率 > 0.8 持续 5 iter → steering 被钉在信任域边界（目标冲突或 trust_region 过小），停止并报告；
- paired success_native 低于同条件 baseline −0.10（描述性 CI 辅助线）→ 任务代价超阈值，停止；
- 任一 loss 非有限值 → 立即停止；
- 达到 20 iter（1000 ep）或 960k 底层步预算上限即停。

**当前状态：已暂停，未启动任何正式 pilot。等待 ① 实现审查（噪声空间 steering 确认）② 训练规模与预算批准。**

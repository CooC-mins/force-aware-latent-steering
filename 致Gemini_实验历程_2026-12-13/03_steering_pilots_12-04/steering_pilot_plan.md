# steering_pilot_plan.md — Steering Pilot 预注册计划（2026-12-04，启动前锁定）

**身份**：critic-guided constrained steering pilot（确定性 residual + critic 梯度；不宣称完整 constrained RL，不单独宣称力安全收益）。

## 1. 锁定规格（与批准执行单一致）

| 项 | 值 |
|---|---|
| 代码 | `steering/pilot_run.py` @ commit 锁定（运行期间不改代码/超参） |
| 条件 | +10mm（qpos[9]+=0.01，与 Gate 1 同协议）、baseline seed1 ckpt（ft_policy_240000_steps.zip） |
| trust_region | 0.5（固定，不扫参） |
| cost_target | **0.201 N**（均值锚点=不劣于 baseline 平均 chunk 成本；标签 c_t = chunk 内 4 底层步 obj×peg oe_ms max） |
| CostCritic | episode 级 80/20（`ep_seed % 5 == 0` → val，episode 完整不泄漏）、weighted MSE w_pos=16.2、val 正样本 MAE 对照全零基线 |
| steering loss | λ·C(obs, ε+Δ) − Q_task(obs, ε+Δ)，Q_task = 冻结 critic_noise 双 Q min；只更新 steering 参数 |
| λ | init=1.0，对偶上升 lr=0.01，按 iter 实测成本均值更新 |
| eval seeds | 60000~60099（100，pre/post 同批配对，记录 init_state_hash 验证配对） |
| train seeds | 70000+iter·50+j（与 eval 不重叠） |
| 规模 | 100 pre + 20 iter × 50 train + 100 post = 1200 eps |
| 评估 | 只评估 final checkpoint；mid-eval 仅作停止条件监控，不作模型选择 |

## 2. 对执行单的一处偏离（显式声明）

**mid-eval**：paired 类停止条件（success/Q/oe 恶化）在 20 iter 中途不可检验，因此增设 mid-eval：iter {5, 10, 15} × 25 seeds（60000~60024）= **+75 eps**，总计 ≤1275 eps ≈ 3.15h，**超出 1200 预算线但在 3.5h 硬上限内**。mid-eval 结果只用于停止条件，不用于挑选 checkpoint。若时间不足（>2.9h）自动跳过 mid-eval；若 >3.05h 不再开新 iter，保证 post-eval 在 3.5h 内完成。

## 3. 停止条件 → 代码实现映射

| 条件 | 实现位置 |
|---|---|
| 任一 loss 非有限 | 每次 critic/steering 更新后检查 → 立即停（跳过 post-eval） |
| λ>100 或连续 10 iter 单调升 | 每 iter 末 |
| residual 累计饱和率 >0.8 持续 5 iter | 每 iter steering 更新阶段饱和率 |
| paired success 降 >0.10（>0.05 预警） | mid/post-eval paired diff（同 seed） |
| 冻结 Q 改善但 paired success 恶化 | mid/post-eval：q_mean 升且 Δsuccess<0 |
| iter≥3 后 critic val 正样本 MAE 连续 3 次 ≥ 全零基线 | 每 iter val 评估 |
| paired oe_ms_peak 恶化 >+1N 或 oe_fti 相对恶化 >10% | mid/post-eval paired diff |
| 20 iter 或 3.5h 硬上限 | iter 循环 + 墙钟检查 |

## 4. 断点续跑

- eval 阶段：jsonl 按 ep_seed 幂等跳过；
- 训练：iter_log.jsonl 记录已完成 iter；chunk 缓冲逐 iter 存 `buffer_iter_XX.npz`；`pilot_state.pt` 存 steering/critic/λ/rng；
- 崩溃后重跑同一命令即续跑。

## 5. 预算与产物

- 预计 ≈3.15 GPU-h（实测 8.9s/ep × 1275 + 更新开销）；硬上限 3.5h ≈ 4.8 元（1.38 元/h）；
- 产物目录 `steering_pilot_2026-12-04/`：run_header.json、pre_eval.jsonl、post_eval.jsonl、mid_eval_iter_*.jsonl、train_iter_*.jsonl、iter_log.jsonl、buffer_iter_*.npz、pilot_state.pt、final_summary.json、STOP.json（若触发）；
- 收尾：`steering_pilot_summary.md` + compact csv + checksums（sha256），完成后暂停等待人工审查，不自动进 5-seed 或扫参。

## 6. 结果解释边界（照录批准文本）

- 成功近似保持且力指标更低 → 有进一步研究信号，但仍不是正式证据；
- 成功近似保持但力指标也近似不变 → steering 没有表现出收益，不能直接进入多 seed；
- 成功下降或力指标恶化 → 停止扩展，回到 cost/Q/trust-region 设计诊断。

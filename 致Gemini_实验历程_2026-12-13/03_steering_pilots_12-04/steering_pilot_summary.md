# steering_pilot_summary.md — Steering Pilot 汇总（2026-12-04）

身份：critic-guided constrained steering pilot（不宣称完整 constrained RL）。单 seed（baseline seed1 ckpt）、+10mm、配对 eval seeds 60000~60099。paired bootstrap（B=2000）为描述性辅助线，不做显著性宣称。


## 0. 运行事实

- 启动于锁定工作树（内容=commit `394a884`/`ec2b6b2`，见 §6 哈希映射）；规格见 steering_pilot_plan.md
- **第 5 iter 后触发停止条件**：`frozen_q_up_but_success_down(mid5, dq=+3.359, dsucc=-0.080)`，elapsed=3450s；总时长 3450s ≈ 0.96 GPU-h ≈ 1.3 元（预算上限 3.5h/4.8 元）
- 完成 episodes：pre 100 + train 250（5 iter × 50）+ mid 25 + post 100 = 475 / 1275 上限
- 只评估 final 参数（iter 5 结束态）；init hash 配对验证：全部一致（n_pairs=100）

## 1. pre/post paired 结果（100 配对 eps，post−pre）

| 指标 | pre 均值 | post 均值 | paired 差 [boot 95%CI] |
|---|---|---|---|
| success_native | 0.690 | 0.720 | +0.030 [-0.050, +0.110] |
| oe_ms_peak (N) | 9.12 | 8.48 | -0.64 [-3.03, +1.53] |
| oe_fti (N·s) | 3.61 | 7.17 | +3.56 [-1.79, +12.10] |
| q_mean（冻结 Q） | -26.50 | -23.14 | +3.36 [-3.21, +10.03] |
| cost_mean（chunk 标签均值） | 0.1858 | 0.2798 | +0.0940 [-0.0612, +0.3137] |
| 首次成功步（双方成功 n=62） | — | — | -5.4 [-10.0, -1.7] |

## 2. 训练逐 iter 轨迹

| iter | train success | oe_ms_peak | oe_fti | cost_mean | q_mean | λ | steering 饱和率 | critic val 正样本MAE | 全零基线MAE |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.680 | 8.90 | 3.42 | 0.1718 | -26.60 | 0.9997 | 0.768 | 6.802256 | 9.374962 |
| 2 | 0.740 | 9.62 | 4.66 | 0.2284 | -22.02 | 1.0000 | 0.931 | 4.125364 | 3.427454 |
| 3 | 0.760 | 9.36 | 3.88 | 0.1960 | -18.42 | 0.9999 | 0.904 | 4.397372 | 3.927094 |
| 4 | 0.700 | 9.27 | 2.65 | 0.1580 | -24.31 | 0.9995 | 0.880 | 4.33775 | 4.577331 |
| 5 | 0.760 | 8.44 | 2.90 | 0.1645 | -17.46 | 0.9991 | 0.884 | 4.218312 | 4.805206 |

mid5（25 配对 seeds，与 post 同参数）paired：Δsuccess=-0.080 [-0.240, +0.040]，Δoe_ms_peak=-2.21 [-6.84, +2.38]，Δoe_fti=-4.52 [-14.06, +1.32]，Δq_mean=-3.83 [-13.34, +4.72]

## 3. 停止条件审计（重要：含实现缺陷披露）

- **触发规则**：`frozen_q_up_but_success_down`（冻结 Q 改善但真实 paired success 恶化）。
- **实现缺陷（如实披露）**：该规则的 Q 比较误用**非配对**均值（pre 100 seeds vs mid 25 seeds），而非预注册意图的同 seed paired 比较。实际 paired 数据：Δq_mean=−3.83 [CI 见上]（Q 在同 seeds 上**下降**而非改善），Δsuccess=−0.080（达 0.05 预警线、未达 0.10 停止线）。**按配对语义，该条件不应触发**；属误触发（false trigger）。
- 其余条件状态：λ 始终 ≈1.0（无发散）；residual 饱和率 iter2~5 连续 >0.8（0.88~0.93，已达 4 连续，再 1 iter 即触发饱和停止）；critic val 正样本 MAE iter2/3 差于全零基线、iter4/5 转好（未达连续 3 次）。
- 注：评估协议含 SAC actor 随机采样（deterministic=False），同一参数在不同 RNG 流位置结果有波动——mid5（25 seeds，fti Δ−4.52）与 post（100 seeds，fti Δ+3.56）的差异即源于此。与 Gate 1 评估协议同源。

## 4. 按预注册三类结论的解释

- post-eval：**success 近似保持**（Δ+0.030，CI 跨 0），**oe_ms_peak 略降**（Δ-0.64N，CI -0.64 [-3.03, +1.53]），但 **oe_fti 明显恶化**：Δ+3.56 N·s（相对 +99%，CI +3.56 [-1.79, +12.10]，远超 +10% 阈值）。
- **判定：第三类——力指标恶化 → 停止扩展，回到 cost/Q/trust-region 设计诊断。**
- 机制线索（描述性）：λ 几乎不动（实测成本均值≈target 0.201，约束处于临界），steering 损失里 −Q_task 项主导 → residual 被钉在 trust-region 边界（饱和率 0.88~0.93）追逐冻结 Q；M0.5 已示冻结 Q 与高接触力正相关（ρ≈+0.5），与 fti 恶化方向一致。critic 级联链条（cost critic 对零膨胀标签的判别力有限）进一步削弱约束效力。

## 5. 产物清单

| 文件 | 内容 |
|---|---|
| pre_eval.jsonl / post_eval.jsonl / mid_eval_iter_05.jsonl | 配对评估原始记录（含 init_state_hash） |
| train_iter_01~05.jsonl | 训练 rollout 逐 episode 记录 |
| iter_log.jsonl | 逐 iter 日志（loss/λ/饱和率/critic val/停止条件） |
| pilot_compact.csv | pre/mid/post/train 全部 episode 紧凑合并 |
| buffer_iter_*.npz / pilot_state.pt | 断点恢复状态（非评估对象） |
| final_summary.json / STOP.json / run_header.json | 终态摘要 / 停止记录 / 运行配置 |
| checksums.sha256 | 本目录产物校验和 |

## 6. 哈希映射说明

pilot 批准后曾为 GitHub 推送清洗历史（移除误入库的 210MB conda 安装包），commit 哈希重写：执行单中 `b3b8f5d`→`fd4aca3`（M0.5）、`ec2b6b2`→`394a884`（pilot 锁定）。**文件内容逐字节未变**，本 pilot 即从该工作树运行。

## 7. 状态

**已暂停，等待人工审查。**未进入 5-seed、未扫参、未改任何训练代码。

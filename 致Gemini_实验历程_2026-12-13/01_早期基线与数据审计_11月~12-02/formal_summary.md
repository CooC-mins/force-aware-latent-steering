# formal_summary.md — 正式重评（共同 96 万 checkpoint × 200 episodes）

日期：2026-12-02 ｜ 输出目录：`formal_reeval_96w_2026-12-02/` ｜ 性质：**描述性汇总，不做统计显著或方法优越宣称**

协议：10 个 ft_policy_240000_steps.zip（baseline seed1-5 / fixed_force_penalty seed1-5），共用固定 200 个 eval seeds（50000~50199），deterministic=False，完整 100 chunk 步，不提前终止；逐 episode 落盘、断点续评；manifest.json 含代码与 checkpoint SHA-256。


## 1. success 汇总表（native / proxy，200 episodes 每格）


| method | seed | n | native | proxy | errors |
|---|---|---|---|---|---|
| baseline | 1 | 200 | 0.800 | 0.795 | 0 |
| baseline | 2 | 200 | 0.670 | 0.670 | 0 |
| baseline | 3 | 200 | 0.785 | 0.785 | 0 |
| baseline | 4 | 200 | 0.830 | 0.830 | 0 |
| baseline | 5 | 200 | 0.820 | 0.820 | 0 |
| fixed_force_penalty | 1 | 200 | 0.820 | 0.820 | 0 |
| fixed_force_penalty | 2 | 200 | 0.835 | 0.835 | 0 |
| fixed_force_penalty | 3 | 200 | 0.815 | 0.815 | 0 |
| fixed_force_penalty | 4 | 200 | 0.840 | 0.840 | 0 |
| fixed_force_penalty | 5 | 200 | 0.835 | 0.835 | 0 |

- baseline: 5-seed native mean=0.781 ± std=0.058（描述性，n=5 seeds）

- fixed_force_penalty: 5-seed native mean=0.829 ± std=0.010（描述性，n=5 seeds）


## 2. 配对描述性指标（按 (seed_no, ep_seed) 配对，共 1000 对）


| seed | mean Δsuccess(ffp−baseline) | mean ΔΣsg(ffp−baseline) | n_pairs |
|---|---|---|---|
| 1 | +0.020 | -83.4 | 200 |
| 2 | +0.165 | -593.4 | 200 |
| 3 | +0.030 | +481.6 | 200 |
| 4 | +0.010 | -25.9 | 200 |
| 5 | +0.015 | -150.3 | 200 |


## 3. 力与四档阈值越限率（同一 rollout 后处理 250/300/350/400）


A = 旧训练口径 chunk 级度量（追溯 F_max=400）；sg = 底层步级 sum_norms_grip（含 pad）；ms = 底层步级 max_single_grip。episode 越限率 = 该 episode 内任一点超阈值的比例。


| method | seed | A_chunk_max(mean) | sg_step_max(mean) | ms_step_max(mean) | A@250 | A@300 | A@350 | A@400 | sg@250 | sg@300 | sg@350 | sg@400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1 | 18.1 | 66.2 | 26.7 | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 | 0.010 | 0.010 | 0.005 |
| baseline | 2 | 26.1 | 51.5 | 19.1 | 0.005 | 0.000 | 0.000 | 0.000 | 0.005 | 0.000 | 0.000 | 0.000 |
| baseline | 3 | 26.9 | 57.7 | 21.2 | 0.005 | 0.000 | 0.000 | 0.000 | 0.005 | 0.005 | 0.005 | 0.005 |
| baseline | 4 | 24.4 | 59.3 | 30.3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.005 | 0.000 | 0.000 | 0.000 |
| baseline | 5 | 25.2 | 54.4 | 17.3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.005 | 0.005 | 0.005 | 0.005 |
| fixed_force_penalty | 1 | 25.0 | 72.6 | 36.0 | 0.005 | 0.000 | 0.000 | 0.000 | 0.035 | 0.025 | 0.020 | 0.020 |
| fixed_force_penalty | 2 | 18.7 | 57.5 | 18.4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.005 | 0.000 | 0.000 | 0.000 |
| fixed_force_penalty | 3 | 20.5 | 75.8 | 39.2 | 0.005 | 0.000 | 0.000 | 0.000 | 0.020 | 0.020 | 0.015 | 0.015 |
| fixed_force_penalty | 4 | 28.0 | 73.8 | 45.8 | 0.005 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| fixed_force_penalty | 5 | 23.4 | 54.2 | 18.8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.005 | 0.005 | 0.005 | 0.000 |


力—时间积分（Σ sum_norms_grip over 400 底层步；换算 N·s 需乘 sim_timestep，见 run_meta.json）：


| method | seed | FTI mean | FTI p95 |
|---|---|---|---|
| baseline | 1 | 2294.9 | 6574.1 |
| baseline | 2 | 2349.0 | 7940.1 |
| baseline | 3 | 1932.4 | 4948.8 |
| baseline | 4 | 2236.1 | 6007.7 |
| baseline | 5 | 2063.9 | 4898.8 |
| fixed_force_penalty | 1 | 2211.5 | 4637.6 |
| fixed_force_penalty | 2 | 1755.7 | 4502.7 |
| fixed_force_penalty | 3 | 2414.0 | 6623.4 |
| fixed_force_penalty | 4 | 2210.1 | 3178.2 |
| fixed_force_penalty | 5 | 1913.6 | 3915.0 |


## 4. 失败、中断与缺失记录


- error episodes: 0（明细见 completeness_report.json）


## 5. 完整性检查


- overall_ok: **True**

| file | n_rows | missing | dup | errors | ok |
|---|---|---|---|---|---|
| baseline_seed1 | 200 | 0 | 0 | 0 | True |
| baseline_seed2 | 200 | 0 | 0 | 0 | True |
| baseline_seed3 | 200 | 0 | 0 | 0 | True |
| baseline_seed4 | 200 | 0 | 0 | 0 | True |
| baseline_seed5 | 200 | 0 | 0 | 0 | True |
| fixed_force_penalty_seed1 | 200 | 0 | 0 | 0 | True |
| fixed_force_penalty_seed2 | 200 | 0 | 0 | 0 | True |
| fixed_force_penalty_seed3 | 200 | 0 | 0 | 0 | True |
| fixed_force_penalty_seed4 | 200 | 0 | 0 | 0 | True |
| fixed_force_penalty_seed5 | 200 | 0 | 0 | 0 | True |


## 6. 产物清单


- `episodes_*.jsonl`：10 个 checkpoint 各自的完整逐 episode 记录（含全部底层步逐接触原始数据，保留在服务器）
- `compact_episodes.csv/jsonl`：逐 episode 紧凑指标（可配对）
- `success_table.csv`、`force_threshold_summary.csv`：汇总表
- `completeness_report.json`：完整性检查明细
- `manifest.json`、`eval_seeds.json`、`run_meta.json`：代码/配置/seeds/checkpoint SHA-256 与运行元数据


*本汇总仅作描述性报告，不构成统计显著或方法优越的宣称。*

# Steering Pilot v5 归档分析（唯一改动：steering 参数跨 iter EMA β=0.5）

- 归档时间：2026-12-05；代码 commit：`f510285`（运行时代码 = commit 1cd6822 锁定版）
- 配置：EMA β=0.5（beta=0.5 per-iter, rollout/eval use EMA, raw trains normally）；其余照 v4a：tr=0.25、critic 400 步/mb8192/cap 800 FIFO/warmup 100 eps/固定 val；N_ITERS=17；mid@5=100 paired、mid@10/15 取消
- warmup：n=100 fti=7.246 critic_steps=400
- 停止原因：`critic_val_worse_than_naive_x3(iter5); paired_oe_ms_peak_worse(mid5, +1.777N, pre=9.07)`（elapsed=4146s）
- 完整性：post_eval=✓，mid@5=✓，final_summary=✓；完成 iter 数=5

## 1. paired post-eval（final 参数，bootstrap B=2000 seed=20261204）

| 指标 | pre | post | paired Δ [CI95] |
|---|---|---|---|
| success | 0.680 | 0.660 | -0.020 [-0.080, +0.040] 跨0 |
| oe_ms_peak | 9.07 | 8.24 | -0.833 [-2.822, +1.166] 跨0 |
| oe_fti | 3.60 | 4.22 | +0.623 [-2.404, +3.686] 跨0 |
| q_mean | -26.79 | -29.95 | -3.159 [-8.149, +2.337] 跨0 |

Δoe_fti 分布补报：median=+0.000，win rate=39/100，worst-case=+97.61，best-case=-108.33。

**success 口径**：点估计触发器（停止规则）与 CI 口径（v1.1 非劣）两套线分开；本轮只写「点估计未明显下降」，禁写非劣成立（100 seeds CI±7pp 证不了 5pp 非劣）。

## 2. mid@5（100 paired，反转主证据）与 final-vs-mid 反转判据

| 指标 | mid@5 paired Δ | post(final) paired Δ |
|---|---|---|
| success | +0.020 [-0.030, +0.070] 跨0 | -0.020 [-0.080, +0.040] 跨0 |
| oe_ms_peak | +1.777 [-0.394, +3.976] 跨0 | -0.833 [-2.822, +1.166] 跨0 |
| oe_fti | -0.454 [-2.986, +1.263] 跨0 | +0.623 [-2.404, +3.686] 跨0 |
| q_mean | +0.996 [-3.244, +5.807] 跨0 | -3.159 [-8.149, +2.337] 跨0 |

反转判据（写死：fti 恶化>1N / success 差>3pp）：Δfti(final−mid)=+1.077 → ⚠ 反转；Δsuccess(final−mid)=-0.040 → ⚠ 反转。

## 3. 逐 iter 轨迹（含 EMA 范数）

| iter | realized fti | spike>7.22 | critic ratio | 跟踪分级 | sat | λ | ema_diff | ema_norm | raw_norm |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.21 | — | 0.847 | 强 | 0.868 | 1.0060 | 1.0528 | 9.522 | 9.786 |
| 2 | 8.85 | ⚠ | 0.973 | 弱 | 0.933 | 1.0584 | 1.1272 | 9.726 | 10.053 |
| 3 | 2.66 | — | 1.029 | 不跟踪 | 0.930 | 1.0489 | 1.3144 | 10.062 | 10.552 |
| 4 | 6.01 | — | 1.055 | 不跟踪 | 0.932 | 1.0730 | 1.3136 | 10.473 | 11.027 |
| 5 | 29.68 | ⚠ | 1.389 | 不跟踪 | 0.978 | 1.3337 | 1.0664 | 10.755 | 11.132 |

- FTI 振幅：全序列 A = 27.02
（A₄ 判线：>7 ✗；v3 基线 10.4 / v4a 7.65）
；spike>7.22 共 2 次（iter [2, 5]）。

## 4. 判读（按预注册，措辞纪律——DS 收窄版）

- 结论（收窄措辞）：步长、critic 数据、更新阻尼三个方向各做了一次粗筛，均未消除振荡；v5 只证明 β=0.5 这一实现不对症（且可能引入相位滞后），不代表所有阻尼无效；继续同层拧旋钮期望收益低。
- 事实层：EMA β=0.5 未消除振荡（A=27.02，高于 v3 10.4 / v4a 7.65），paired 各维度无改善且 final-vs-mid@5 两项反转均触发；critic 自 iter3 起连续三轮输 naive。
- 主判据：A₄≤5.2（或部分改善带 5.2–7+佐证）、单 iter≤7.22、final-vs-mid@5 反转消失（≤1N/≤3pp）——逐条见 §2/§3 表格；
- 次判据：success 只写点估计未明显下降（禁写非劣）；点估计方向补 median/win rate/worst-case；critic 跟踪分级（强/弱/不跟踪）与 sat 轨迹见 §3；
- 若 sat 仍钉 0.9+：按预注册注记，下一审查项=目标尺度匹配（λ·C 与 −Q 相对梯度量级，D2-③），不继续加阻尼；
- 不进 5-seed；下一步按决策：v5 finisher → D2 四模块离线诊断 → 决策门；D2 前不开新 pilot。

## 5. 产物清单与 checksums

| 文件 | sha256（前16） |
|---|---|
| STOP.json | 0660ecb3afad07cd |
| final_summary.json | 8cf03031f01b2a76 |
| iter_log.jsonl | 099a8acea5c81c6c |
| mid_eval_iter_05.jsonl | 6c21ed316ef7809e |
| pilot_v5_paired_compact.csv | e5e2e523a41601e3 |
| post_eval.jsonl | f9cf341ffb83b283 |
| pre_eval.jsonl | e9c84088356dbdb3 |
| run_header.json | 5a88f330d8e9e34d |
| train_iter_01.jsonl | 16c95b0803bed51d |
| train_iter_02.jsonl | 8283338b10d022fd |
| train_iter_03.jsonl | c42ca2459945f32f |
| train_iter_04.jsonl | dc51b6e3f8c7fd51 |
| train_iter_05.jsonl | 49212f83495db453 |
| v5_analysis.json | 5353629d91189f56 |
| val_episodes.json | 015cbedede51e922 |
| warmup.jsonl | 8527d55281af8f61 |

（buffer_*.npz、pilot_state.pt、console.log 为大文件本地保留，未纳入表。）

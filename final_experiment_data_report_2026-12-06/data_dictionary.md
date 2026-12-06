# data_dictionary.md — 字段字典（final experiment data report, 2026-12-06）

约定：所有条目基于归档事实；未归档字段标 not_logged / not_run / not_evaluated。
Δ（delta）方向统一为 **Δ = method − baseline**（全文一致）。

## 1. 结局与安全指标

| 名称 | 定义/公式 | 单位 | 分母 | 聚合层级 | 来源文件 | 缺失/备注 |
|---|---|---|---|---|---|---|
| success | episode 内达到成功判据（native 判据，robomimic Square 装配完成）=1/0 | 0/1 | episode 数（如 200/100/50） | episode → seed → all-5 | formal_reeval success_table.csv；gate1_grid_a episodes jsonl | success_proxy 仅在 reeval 记录（s1 baseline proxy=0.795 vs native 0.800，其余一致） |
| oe_fti | Σ_steps sum_norms × DT（DT=0.05s, control_timestep=1/20Hz，每底层步含 25 物理 substep）；object-env 组逐底层步接触范数和的时间积分 | N·s | episode 内底层步（400） | step → episode → pair → seed → all-5 | run_meta.json（formal_reeval）；d2plus_report；episodes_s*_*.jsonl | — |
| oe_ms_peak | episode 内最大**单**接触范数（object-env 组 max-single） | N | episode | step → episode | episodes jsonl schema（intervention_results.json） | — |
| oe_sum_peak | episode 内单步 sum_norms 峰值（object-env 组步级和） | N | episode | step → episode | episodes jsonl / contactgroup_stats.json | — |
| gripper_obj_peak / gripper_obj_ms_peak | gripper-object 组 episode 峰值（sum 口径 / max-single 口径） | N | episode | episode | contactgroup_stats.json | — |
| old_sg_peak | 旧训练口径 sum_norms_grip 峰值（gripper×任意对象接触，含撞环境大碰撞） | N | episode | episode | contactgroup_stats.json；contactgroup_analysis md | 90.9% episode 与新口径逐点相等，9.1% 尾部大碰撞 episode 不等 |
| contact_steps | episode 内 oe_sum>0 的底层步数 | steps | episode | episode | episodes jsonl | — |
| Delta（Δ） | Δ = method − baseline；success 差为百分点（小数×100），力指标为物理量差 | 视指标 | pair | pair → seed/all-5 | 全部 paired 结果 | 方向统一性已核对（recompute_checks units_direction） |

## 2. 统计推断约定

| 名称 | 定义/公式 | 单位 | 分母/重采样单位 | 来源文件 | 备注 |
|---|---|---|---|---|---|
| paired bootstrap 95% CI | 百分位法，B=2000；重采样单位=配对 episode | 视指标 | Gate1A：500 pairs（all-5）/100（逐 seed），rng=20261205 | grid_a_results.json / intervention_results.json bootstrap 字段 | 本报告 gen_tables.py 用同参数复算 T5/T10 Δoe_fti，与指南引用值逐位一致 |
| ffp 分层 bootstrap | B=2000，分层 seed+episode 重采样，rng=20261203（contactgroup_analysis.py:229） | 视指标 | 1000 对（200×5） | contactgroup_stats.json | success_stratified_objpeg_2026-12-02.json 为**另一次 bootstrap 执行**（如 oe_ms_peak boot CI [-1.973,3.908] vs stats [-2.044,3.997]），以 contactgroup_stats.json 为准 |
| D2+ pairwise bootstrap | B=1000；n_pairs=1e6 随机对，平局（tie）不计分母（n_valid 为有效对） | acc | n_valid | d2plus_results.json pairwise 字段 | tie_frac≈0.475-0.538 |
| Wilson 95% CI | p 的 Wilson score 区间，z=norm.ppf(0.975)≈1.959964 | p | n_eps | T04（本脚本复算） | seed5 42/50 Wilson [0.7149,0.9166]，与 PROTOCOL_AMENDMENT [0.715,0.917] 一致 |
| seed 级 t CI | mean ± tcrit×std/√n，tcrit=2.776（df=4, n=5 seeds） | 视指标 | 5 seeds | contactgroup_stats.json seed_t_CI | — |
| paired t CI | 配对差的 t 区间 | 视指标 | pairs | success_stratified t_CI | — |
| 转移矩阵 n00/n01/n10/n11 | n_ij：baseline 结局=i、filter 结局=j 的配对 episode 数；Δsuccess=(n01−n10)/N 恒等 | episodes | N | intervention_results.json transitions | 每臂 n00+n01+n10+n11=N 恒等已核对 |
| 干预标记 I | 权威标记=step tuple 第 4 位 flag（step[4]）；触发规则 oe_sum_pre > T（**严格大于**，gate1_filters.py） | 0/1 | step | intervention_results.json intervention_marker_reconstruction | I=0 不能当严格反事实（无轨迹 RNG 同步信息，audit _limitation） |

## 3. Steering / critic 字段

| 名称 | 定义/公式 | 单位 | 聚合层级 | 来源文件 | 缺失/备注 |
|---|---|---|---|---|---|
| d_x, sigma_C, ‖delta_used‖ OOD 三量 | 阶段 A 冻结 q_x99=4.7771（特征）、q_delta99=0.500000（Δ 范数）；阶段 B（ensemble 后）冻结 q_sigma99=4.599979 | 特征/范数/FTI 单位 | sample | r1_2026-12-05/ood_thresholds.json | post-eval 未执行 → ood_trigger=n/a（既非 true 也非 false） |
| C_pess | mean + 1.0 × population_std，原始 FTI 单位（ensemble 三成员池化预测） | N·s | sample → batch | r1 sanity.json / r1_report.md §5 | — |
| critic MAE ratio vs naive | val_mae / naive_mae，naive=该折训练池全局均值常数预测 | ratio（<1 优于 naive） | fold | d2_results.json m1；d2plus_results.json t1 | pred_var/var_ratio 字段 not_logged |
| pairwise ranking accuracy | 1e6 随机对中 pred 排序与 label 排序一致的比例；平局不计分母 | acc | n_valid 对 | d2plus pairwise | MSE 未存档 val 预测 → 不可得 |
| LORO | leave-one-run-out：4 folds（v2/v3/v4a/v5 轮流作 val），train/val run 无交叉 | — | fold | d2_results.json m1 | — |
| remaining oe_fti 标签 | 0.05 × 从 chunk 首子步到 episode 末的 Σ oe_sum（4 接触对求和：SquareNut×table/peg 等 object-env 对） | N·s | chunk | d2plus_report §标签定义；R1 r1_report.md §2 | D2/D2+/R1 逐位一致 |
| q_task | min(Q1,Q2) of critic_noise（checkpoint 冻结双 Q） | Q 单位 | batch | steering M0_REPORT；R1 r1_report.md §7 | R1 用 frozen baseline seed1 的 min(Q1,Q2) |
| sat / trunc rate | trust-region 投影后饱和/截断比例（批级+累计） | 比例 | iter/step | iter_log.jsonl steering_sat_rate_iter；r1 sanity | — |
| norm_pre / norm_post | trust-region 投影前/后 Δ 范数 | 范数 | iter | d2_results.json m3 norm_pre_vs_tr | **v1 iter_log 未聚合 norm_pre（not_logged）**；全部 iter_log 均无 norm_pre 聚合字段 |
| λ 对偶更新 | Δλ = 0.01·(fti − 3.61)（机械关系逐位成立，max err ≤5e-7）；AdaptiveLagrangian λ←max(0, λ+lr·(实测−target)) | — | iter | d2_results.json m2 mech_check | v1 标签为 cost（target 0.201），v2 起为 remaining oe_fti（target 3.61） |

## 4. 缺失字段清单（汇总）

- norm_pre_mean/p90：全部 steering iter_log 未聚合 → **not_logged**（v1 亦无 naive 基线 → critic_ratio 不可得）。
- pred_var / var_ratio：D2+ 未记录 → **not_logged**；quantile 等 critic 变体未训练 → **not_run**。
- GPU 型号：全部 run not_logged；gpu_hours_logged 一律 not_logged（外部「314 GPU·h」无出处）。
- success_stratified_objpeg_2026-12-02.json 不含 success 指标；其 force 指标 boot CI 与 contactgroup_stats.json 为两次独立 bootstrap 执行，数值略有差异，以 contactgroup_stats.json 为准。
- Gate1A T5/T10 四臂 Δoe_fti 未归档（归档仅 T21 两臂）；本报告 gen_tables.py 复算并标 exploratory_recompute。
- 校准归档仅 seed2-5；seed1 参照值 0.72（36/50）来自 pilot 校准（gate1_2026-12-03/calibration.json）。
- R1 post-eval / OOD 触发 / Gate1 first / replication：not_run（sanity 未过封箱）。

# steering_d1_constraint_diagnosis.md — D1 约束重构离线诊断（2026-12-04）

范围：仅离线分析既有数据（pilot 250 train eps + M0.5 calib 150 eps）；禁止 steering 训练/新 rollout，本轮只离线训练 CostCritic 候选。描述性，不做显著性宣称。复算：steering/d1_diagnosis.py。


## 1. 配对规则修复（D1#1）

- `check_paired_stops` 已修：Q/success 比较一律按共同 ep_seed 精确配对；eval seeds 非 pre 子集或存在未配对行 → `ValueError` 拒绝比较（禁止 pre-100 边际均值 vs mid-25 边际均值）。
- 回归单测 `test_paired_rule_requires_common_seeds` 已加（场景：非子集拒绝 / paired Δq=0 不误触发 / 真实配对恶化必触发），通过。

## 2. 数据口径说明

- pilot 缓冲仅存 chunk 级 c_t（oe_ms max），无 per-substep oe_sum → V1 用代理 V1p = DT×Σ_{t'≥t} c_{t'}；
- 代理有效性（calib 精确 oe_sum 数据，episode 级 chunk0）：Spearman(代理, 精确 remaining fti) = **0.974**（n=150）。

## 3. CostCritic 候选离线 val 结果（D1#3）

| 标签 | train 正样本率 | val MAE | val 正样本MAE | 全零基线MAE | chunk ρ(全部) | chunk ρ(正样本) | top10% 命中 | ep full ρ vs oe_fti | ep full ρ vs oe_ms_peak | ep early20 ρ vs oe_fti |
|---|---|---|---|---|---|---|---|---|---|---|
| V0_chunk_c | 0.0589 | 0.53 | 4.3777 | 4.8052 | 0.234 | 0.308 | 0.336 | 0.755 | 0.731 | 0.228 |
| V1p_remaining_fti_proxy | 0.2551 | 0.4733 | 1.2915 | 1.5622 | 0.532 | 0.134 | 0.446 | 0.618 | 0.609 | 0.77 |
| V2a_exceed5N | 0.0102 | 0.0472 | 0.475 | 1.0 | 0.168 | None | 0.214 | 0.77 | 0.737 | 0.066 |
| V2b_relu_c-5 | 0.0102 | 1.3233 | 5.419 | 8.1928 | 0.18 | 0.251 | 0.206 | 0.587 | 0.532 | 0.078 |
| V3_clip10 | 0.0589 | 0.2682 | 2.5759 | 3.4384 | 0.204 | 0.424 | 0.326 | 0.835 | 0.793 | 0.134 |

## 4. λ 反事实模拟（D1#4，不重训 steering）

| iter | train cost_mean | λ(as-run, target 0.201) | train oe_fti | λ(若 target=oe_fti 3.61) |
|---|---|---|---|---|
| 1 | 0.1718 | 0.9997 | 3.42 | 0.9981 |
| 2 | 0.2284 | 1.0000 | 4.66 | 1.0086 |
| 3 | 0.1960 | 0.9999 | 3.88 | 1.0113 |
| 4 | 0.1580 | 0.9995 | 2.65 | 1.0017 |
| 5 | 0.1645 | 0.9991 | 2.90 | 0.9947 |

- as-run：λ 全程 ≈1（chunk 成本在 0.201 目标附近波动，约束不参与优化）——与 pilot 观察一致；
- 若目标=realized episode oe_fti（pre 基线 3.61）：iter 2 起 λ 被实际数据推高（该 iter 实测 oe_fti=4.66 > 3.61）。

## 5. 推荐主方案（D1#5）

**推荐唯一主改动：CostCritic 标签从即时 chunk 成本 c_t 改为 remaining episode oe_fti（V1）；λ 对 realized episode oe_fti 做对偶更新，target = 同批 +10mm 预评估基线 3.61 N·s；trust_region=0.5 与冻结 Q 不变。**

证据：
1. **早识别决定性优势**（本轮判据：『比 c_t 更早识别高力轨迹』）：chunk 20 处预测与最终 episode oe_fti 的 Spearman ρ，V1p=**0.77**，V0=0.228，其余变体 ≤0.14。V1 标签（=cost-to-go）天然包含未来信息，是唯一能在 episode 早期识别高力轨迹的标签；
2. 代理标签有效性：calib 精确数据上 V1p 代理与精确 remaining fti 的 episode 级 ρ=0.974，代理可用；但 Pilot v2 数据采集应增存 per-substep oe_sum（或 chunk oe_sum_sum），使 V1 标签精确（本轮数据缺口已记录）；
3. 全 episode 排序：V3_clip10 ρ=0.835 最高、V0=0.755、V1p=0.618；全 episode 排序只能在事后知道，不具备干预时效，故不作主判据（V3 留作备选）；
4. λ 反事实：as-run chunk 目标下 λ 恒 ≈1（约束不参与优化，复现 pilot 病灶）；若 target=oe_fti 3.61，则 iter 2（实测 4.66 > 3.61）起 λ 被推高至 1.0086——约束在真实恶化发生的同一 iter 即参与；
5. λ、CostCritic、论文主安全指标三者同口径（oe_fti），消除『约束目标与恶化指标不一致』的结构性错配。

**V1 的已知代价（如实记录）**：标签含未来信息，CostCritic 实际学的是 on-policy cost-to-go，(obs, noise) 中 noise 只解释当前 chunk 的贡献，主要负载在 obs 上；pilot 数据仅 250 eps 单 seed，候选间差异为描述性。

## 6. 峰值尾部声明（D1#6）

V1（remaining oe_fti）约束的是力-时积分均值，不保证峰值尾部（oe_ms_peak）改善；若 Pilot v2 后峰值尾部仍无改善，后续可考虑追加独立 peak/exceedance 约束（本轮不实现）。

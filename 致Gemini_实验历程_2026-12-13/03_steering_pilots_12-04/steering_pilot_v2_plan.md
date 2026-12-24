# Steering Pilot v2 预注册计划（remaining-FTI 约束重构）

- 日期：2026-12-04
- 依据：D1 离线诊断（`steering_d1_constraint_diagnosis.md`，commit 39f0bf1）+ 用户批准决定
- 代码：`steering/pilot_v2_run.py`（本计划批准后锁定；paired 规则复用 v1 修复版 `check_paired_stops`）
- 性质：critic-guided constrained steering pilot，不宣称完整 constrained RL

## 与 v1 的差异（唯一主改动簇：约束口径统一到 oe_fti）

| 项 | v1 | v2 |
|---|---|---|
| CostCritic 标签 | 即时 chunk 成本 c_t = max oe_ms | **remaining episode oe_fti**（当前 chunk 至 episode 结束） |
| 标签来源 | chunk max（缓冲仅存 max） | **逐底层步 oe_sum 精确记录**，标签 = 0.05 × 后缀和（与冻结指标 object_env_fti 同口径；禁用 D1 代理） |
| critic 损失 | weighted MSE（w_pos=16.2，针对零膨胀） | **普通 MSE** |
| critic 验证基线 | 全零基线 | **预测全局均值 remaining FTI 的 naive 基线** |
| λ 更新依据 | realized chunk cost_mean（target 0.201） | **realized episode oe_fti（target 3.61）** |

不变项：trust_region=0.5、冻结 Q（critic_noise）与冻结 diffusion、DSRL baseline seed1、+10mm、
CostCritic 架构（51 维输入 =(obs, base_noise+Δ)）、lr_critic=lr_steering=3e-4、
critic 200 / steering 100 更新每 iter、λ_init=1.0、λ_lr=0.01、torch_seed=0。

## 规格

- pre/post 同批 paired eval seeds 60000–60099（n=100）；train seeds 70000+（与 eval 不重叠）
- 100 chunks 不早停；只评估 final checkpoint，不做 iter 选择
- 规模：100 pre + 1000 train（20 iter × 50）+ 100 post = 1200 eps；
  另有停止条件监控用 mid-eval（iter 5/10/15 × 25 seeds = 75 eps，沿用 v1 已声明的偏离，仅作停止监控）
- 预算：~1275 eps ≈ 3.15h，硬上限 3.5h / ~4.8 元

## 停止条件

沿用 v1（D1 修复版配对规则）：loss 非有限；λ>100 或连续 10 iter 单调升；
paired success 降 >0.10（>0.05 预警）；frozen_q_up_but_success_down（paired）；
paired oe_ms_peak 恶化 >+1N；paired oe_fti 相对恶化 >10%；20 iter / 3.5h 硬上限。

新增（本轮批准）：
1. **约束实现失效**：iter>3 起，realized mean oe_fti > 3.61×1.05 持续 3 iter，
   且 λ 在这 3 iter 中完全不升（Δλ ≤ 1e-9，检测实现级冻结）→ 停。
   （操作化说明：用「λ 完全不升」而非绝对阈值；λ_lr=0.01 下正常实现对 5% 违规每 iter +0.002，
   若用 λ<1.05 之类绝对阈值会误杀正确实现。）
2. **critic 无效**：val MAE ≥ naive 全局均值基线，连续 3 次 → 停。
3. **饱和且双恶化**（mid-eval paired）：λ 较上次 eval 上升、residual 饱和率 >0.8、
   paired Δsuccess<0 且 paired Δoe_fti>0 → 停。

（v1 的「residual 饱和率>0.8 持续 5 iter」单独停止条件被上述第 3 条组合条件取代——
v2 中饱和需与 λ 上升且双恶化同时成立才停。）

## 启动前预检（全部通过才启动）

1. ✅ exact-FTI 标签复算测试（`test_exact_fti_label_recompute`）
2. ✅ 标签泄漏测试（`test_no_label_leakage`：改未来力 → critic 输入逐位不变；输入维=51 无力通道）
3. ✅ episode 划分不相交（`test_episode_disjoint_split`）+ λ 对偶更新规则（`test_lambda_dual_update_rule`）
4. D1 paired stop 规则回归（`run_steering_m0_tests.py::test_paired_rule_requires_common_seeds`）
5. ≤3 eps 无训练冒烟（PILOT_V2_SMOKE=1：0 更新，验证日志/标签/数值有限 + 在线不变量
   `remaining_fti_labels[0] == episode oe_fti`）

## 判读边界

- 只验证 remaining-FTI 约束能否主动压制 oe_fti 且不牺牲 success；不保证 oe_ms_peak 尾部改善（峰值继续独立监控）
- 三类结论沿用 v1：成功保持+力更低=研究信号 / 成功保持+力不变=无收益不进多 seed / 成功降或力恶化=停止扩展回诊断
- 若 λ 正常激活但 success 或 FTI 无改善 → 不进 5-seed，继续诊断冻结 Q 与 trust region
- 若 v2 成功，再讨论独立 peak/exceedance 约束

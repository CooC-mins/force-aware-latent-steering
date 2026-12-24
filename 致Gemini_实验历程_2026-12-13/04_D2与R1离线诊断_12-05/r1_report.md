# R1 离线冻结 critic + 固定 λ：封箱报告

```text
gate0=pass
sanity=fail
ood_trigger=n/a
gate1_first=not_run
gate1_replication=not_run
```

- 执行单：`转告KimiCode_R1离线冻结critic与固定λ_2026-12-05.md`（判据写死，全程未改）
- 封箱决策（2026-12-06，批准原文）：按执行单封箱，不启动正式 post-eval，不运行 R1-OOD 或第二训练 seed；不做探索性 bug hunt，不延长 steps，不调整 lr/λ/β/tr/损失或数据。
- 结论（唯一允许口径，执行单 §5/§8）：**R1 离线优化未通过预注册的 sanity（优化充分性检查）**。本实验未走到可评估行为的阶段，不承担任何方法有效性结论。

## 1. 论文口径（批准措辞）

R1 在固定的 2000 步离线训练预算下，将 holdout 悲观预测 cost 降低了 14.1%，但未达到预注册的 20% 优化充分性门槛，因此未进行正式行为评估。该结果不能用于判断离线潜空间转向的真实行为有效性；训练预算、目标权衡与优化难度之间的影响无法在当前实验中区分。离线训练中仍观察到较高的信任域饱和比例（sat=0.942），但该现象仅作为优化层描述。

禁止表述："R1 行为阴性""R1 没有降低接触力""离线 steering 失败"。

## 2. 数据与防泄漏（执行单 §1）

- 池化：v2/v3/v4a/v5 steering buffer（含 v4a/v5 warmup），**v1 样本数=0**（显式确认）；1300 episodes / 130000 chunks；标签 = remaining `object_env_fti` 精确标签（与 D2/D2+ 逐位一致），label mean=4.1667。
- 输入：X = concat(obs(23), nu=base_noise+delta_used(28)) → 51 维，无标准化器（D2+ 实际实现不拟合标准化器 → R1 不加，配置中显式写明）。
- 划分：episode 级 80/20、按 run 分层、seed=20261205 → train 1040 eps / holdout 260 eps，同 episode 不跨侧。
- 防泄漏检查全过：train/holdout 无 episode 交集；eval seeds 60000–60099 / 60100–60199、smoke env seeds 69900–69901 与池化 ep_seed 无交集。
- 逐文件 sha256 与标签统计见 `data_manifest.json` / `r1_config.json`。

## 3. 单元测试（执行单 §4.1）：6/6 全过

`unit_tests.json`：①注入前后 DP/Q/三成员 critic 逐位不变 ✓；②零残差初始化 delta_used=0 且与 M0 基线路径一致 ✓；③投影后 ‖Δ‖≤0.25+1e-6 ✓；④数据无 v1、train/holdout 无交集、eval 数据不在训练池 ✓；⑤训练 step 中 rollout 调用计数严格为 0 ✓；⑥同配置同种子可复现，三成员预测/sigma_C/C_pess 形状与单位正确 ✓。

## 4. smoke（执行单 §4.2，不计作正式结果）

- 管线 smoke（`r1_smoke_2026-12-05/`，critic 50 步 / steering 20 步）：前向、反向、保存、加载（critic 与 steering 均逐位一致）、评估接线全部验证通过。
- 环境 smoke：2 个配对 episodes，seeds=69900–69901，paired=True、init_state hash 配对一致、runtime_ok=True（41.9s）。仅查运行错误，不进入 R1 结果。

## 5. 冻结 critic ensemble（执行单 §2）

- CostCritic(51→256→256→1)，Huber β=1.0 原始 FTI 标签尺度，Adam lr=3e-4，mb=8192，固定 5000 步（继承 D2+ 每折固定预算，§2.2 直接继承固定值）；成员种子 101/202/303；训练数据 = 全部合法池化数据（§1.2.2）。
- final_loss：101→2.803591，202→2.164177，303→2.638473。**可复现性**：正式 run 曾在 steering 训练开始处中断，完整重跑后三成员 final_loss 与中断前逐位一致。
- 池化拟合（参考，非闸门）：ensemble MAE=2.7757 vs naive=7.0336，ratio=0.3946。
- 冻结规则：C_pess = mean + 1.0×population_std（原始 FTI 单位），mu/sigma/pess 三者均记录。

## 6. OOD 覆盖阈值（执行单 §7.1，训练前冻结）

- 阶段 A（任何训练前）：q_x99=4.7771，q_delta99=0.500000。
- 阶段 B（ensemble 训练后、steering 训练前）：q_sigma99=4.599979。冻结顺序写入 `ood_thresholds.json` 与配置。
- post-eval 未执行 → 未产生 post-eval OOD 诊断，`ood_trigger=n/a`（既非 true 也非 false）。

## 7. Steering 离线训练（执行单 §3）

- ResidualSteering 23→128→128→28，末层零初始化（零残差），obs-only 输入（沿用 v4a/M0 实际实现；执行单公式歧义已在 `r1_config.json` 标注）；tr=0.25 可微投影；固定 λ=1.15；β_norm=0.01；lr=3e-4（继承 v4a/M0）；全批量 n=104000；固定 2000 步；seed=7001；训练中 rollout 调用=0；只保存 step 2000 final checkpoint。
- 目标：L = −Q_frozen(obs,ε+Δ) + 1.15·C_pess(obs,ε+Δ) + 0.01·‖Δ‖²，Q = 冻结 baseline seed1 的 min(Q1,Q2)（critic_noise），全部网络参数 requires_grad=False。
- 训练曲线（每 50 步，全表见 `steering_train_log.json`）：objective 24.1746(step1) → 23.8632(50) → 23.7699(100) → … → 23.5173(2000)；q_mean −21.2466 → −21.0877；pess_mean 2.5461 → 2.1121；norm_pen 稳定在 ≈6.2e-4。无 NaN/Inf。

## 8. sanity 全表（执行单 §5，正式 post-eval 前的硬门槛）

holdout n=26000（`sanity.json`）：

| # | 条件 | 结果 | 数值 |
|---|---|---|---|
| 1 | 数值与总体下降 | **pass** | 无 NaN/Inf；objective 首 10% 均值 23.8141 → 末 10% 均值 23.5196 |
| 2 | 预测 cost 可优化 | **fail** | mean C_pess(Δ=0)=1.6793，mean C_pess(Δ_final)=1.4427，ratio=**0.859**（要求 ≤0.8 且两者均正；两者均正 ✓） |
| 3 | Δ 未塌缩未爆炸 | **pass** | median‖Δ‖=0.2500 ≥ 0.01；std(Δ)=0.0471 > 1e-6；max‖Δ‖=0.2500 全在 tr 内；全元素有限 |
| 4 | 日志完整 | **pass** | predicted Q 变化 +0.1333；mu_C 1.3766→1.1689；sigma_C 0.3028→0.2738；C_pess 1.6793→1.4427；Δ 范数分位数与 sat=0.9418 齐全 |

**判定：sanity=fail**。C_pess holdout ratio=0.859，仅下降 14.1%，未达到预注册的至少 20%。sat=0.942、训练曲线未平台化仅作为优化层状态描述，不构成延长预算或放宽门槛的理由（批准决策原文）。未发现具体、可复现的实现 bug，不满足"修 bug 后重跑一次 sanity"的条件。

## 9. 未执行项声明（执行单 §6/§7，因 sanity fail 全部不启动）

- 未进行正式 post-eval：无 realized FTI / success / oe_ms_peak / 首次成功步 / paired bootstrap / predicted–realized gap 任何数值；本报告不含、也不得补算此类结果。
- 未启动 R1-OOD 修复（ood_trigger=n/a，且首轮行为评估不存在）。
- 未启动第二训练 seed（7002）。

## 10. GPU 时间与产物

- GPU：critic ensemble 31.9s + steering 1426.1s = 正式 run 合计 1464.7s；另 smoke ≈21s、环境 smoke ≈42s、中断的首次尝试 ≈39s。总计 ≈26 min，低于 2 h 预算。
- 产物（本目录，全部见 `checksums.sha256`）：`r1_config.json`、`data_manifest.json`、`split_manifest.json`、`leakage_checks.json`、`unit_tests.json`、`ood_thresholds.json`、`ood_pooled_samples.npz`、`critic_member_{101,202,303}.pt`、`steering_final_seed7001.pt`、`steering_train_log.json`、`sanity.json`、`stage1_summary.json`、`r1_report.md`、`checksums.sha256`；smoke 产物在 `r1_smoke_2026-12-05/`；控制台日志 `r1_2026-12-05_console.log`（仓库根）。
- 复现：`/data/miniconda/envs/dsrl/bin/python steering/r1_offline.py`（无参数；`R1_SMOKE=1` 为 smoke）；单元测试 `tests/run_r1_tests.py`；环境 smoke `steering/r1_env_smoke.py`。

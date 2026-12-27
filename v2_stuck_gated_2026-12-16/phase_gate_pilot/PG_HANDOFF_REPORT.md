# 物理相位/卡阻双专家潜路由 4 臂不早停预注册报告（2026-12-27 05:20:20）

## 0. 强制元字段与协议核验

| 字段 | 值 |
|---|---|
| `study_type` | `pre_registered_pure_training_4arm_nonstop_physical_phase_stall_gate_dual_expert_routing` |
| `seed_segment` | `763200-763399 (fresh zero-exposure segment, n=200, ps 40 each; offset +10mm; verified 0 overlap with all prior ep_seed)` |
| `dev_exposure_count` | `0 new dev simulations (dev 79500-79599 and sealed 81000-81199 both untouched)` |
| `determinism_mode` | `same_proc_cublas_locked_shared_base_dp_full_closed_loop_nonstop_400_steps` |
| `code_and_ckpt_sha256_16` | `{"run": "e389b3fafa6e3ee8", "core": "fdeb47f9d2bdc4dc", "analyze": "b3ca7e4c5b79650b", "base_dp_ckpt": "e4b391aedc33e8a9"}` |
| `metric_scope` | `{"horizon": "100 chunks (400 steps) NO early stop in all 4 arms; success=cumulative is_success latch; oe_fti/oe_ms_peak over full fixed 400 steps; all arms raw predict_diffused without adm15", "gate_rules": {"gate_constants": {"K_MIN_CONTACT": 8, "W_CONTACT": 2, "F_CONTACT": 0.8, "K_MIN_STALL": 20, "W_STALL": 3, "F_STALL": 2.0, "D_STALL": 0.5, "K_FALLBACK_STALL": 50}, "contact_gate": "switch latched at start of chunk ci>=8 iff mean f_mean (N) over last 2 completed chunks >=0.8; pure physical signals, no is_success oracle in gate"}, "stall_gate_rule": "switch latched at start of chunk ci if ci>=50 fallback OR (ci>=20 and mean f_mean of last 3 chunks >=2.0 N and mean disp_mm of last 3 chunks <0.5 mm/step); gate inputs are logged rounded f_mean(4dp) and disp_mm(4dp)", "primary_fixed_sequence": "Bonferroni M=2 across 2 candidates (97.5% CI, B=10000 shared bootstrap idx). Step1: d_succ(candidate - baseline) CI lo > 0. Step2 (conditional on Step1 for familywise alpha control): on baseline observed easy subset, paired d_easy_ret(candidate - CBF_t0) CI lo > 0 (bootstrap over fixed n_easy subset with separate rng stream) AND easy_ret point >=0.94. Subset CI conditions on observed baseline-easy set.", "secondary_metrics": "FTI reduction (d_fti Bonf97.5% CI upper<0), MS_peak non-inferiority (d_ms Bonf97.5% CI upper<0.5N), hard_rec Wilson95, switch_rate/unswitched_n/easy_strict_i0_protected_frac, 5 policy_seed cluster breakdown", "legacy_g123_not_used": "Claude-version G1 adm15+0.05 point gate and G3 full-horizon MS_peak CI<0 gate are retired for this study; PT legacy result remains archived unchanged as g12_full_pass_g3_fail", "force_caliber_disclosure": "oe_* from corrected EnvForceExtractor obj×(peg∪env) contact force; differs from CBF training penalty on gripper cfrc_ext>400N"}` |
| `falsification_rule` | `{"pareto_ok_candidates": [], "step1_succ_only_candidates": [], "easy_only_candidates": ["StallGate"], "recommended_next_stage_candidate": null, "w_key": "easy_protection_only_no_sig_succ_gain", "auto_run_new_sim": false, "requires_user_approval_for_followup": true, "dev_and_sealed_untouched": true, "wording": "无候选过第 1 步成功率显著增益门，但有候选 easy_ret 达到 0.94 下限。如实报告易保留但成功率增益未显著，供内部判断门触发是否过晚/过少，不触碰 dev/sealed。"}` |

- PREREG mtime 未改动：`True`；全部 200 行 4 臂 400 步无 NaN；从 JSONL 逐 chunk 记录离线复算 `switch_ci` 与日志完全一致；未切换局 I=0 违例 0，已切换局前 `switch_ci` chunk 轨迹与 baseline 不一致数 0。
- baseline succ=0.7550（n_easy=151, n_hard=49）；CBF_t0（不早停全程 CBF）succ=0.7250、easy_ret=0.7815、hard_rec=0.551。

## 1. 四臂总体表现

| 臂 | succ | easy_ret（对 base easy） | hard_rec | FTI 均值 | MS 均值 | 切换率 | 切换 chunk 中位数 |
|---|---|---|---|---|---|---|---|
| `baseline` | 0.7550 | 1.0 | 0.0 | 41.61 | 8.687 | None | None |
| `CBF_t0` | 0.7250 | 0.7815 | 0.551 | 31.49 | 8.321 | None | None |
| `ContactGate` | 0.7400 | 0.9073 | 0.2245 | 34.54 | 9.448 | 0.96 | 16.0 |
| `StallGate` | 0.7850 | 0.9934 | 0.1429 | 30.44 | 9.126 | 1.0 | 50.0 |

- CBF_t0 相对 baseline 配对差：`d_succ 95%CI [-0.03, -0.105, 0.045]`、`d_succ Bonf97.5 [-0.03, -0.115, 0.06]`、`d_FTI 95%CI [-10.1218, -25.8729, 5.2684]`、`d_FTI Bonf97.5 [-10.1218, -28.3003, 7.4425]`。

## 2. 候选层级固定顺序主门裁决（Bonf M=2 97.5% CI）

| 候选 | succ_total | d_succ 对 base [Bonf97.5] | easy_ret | 对 CBF_t0 的 d_easy（base-easy 子集 [Bonf97.5]） | hard_rec | d_FTI [Bonf97.5] | d_MS [Bonf97.5] | Step1 succ | pass_primary_pareto |
|---|---|---|---|---|---|---|---|---|---|
| `ContactGate` | 0.740 | `[-0.015, -0.07, 0.04]` | 0.9073 | `[0.1258, 0.0464, 0.2053]` | 0.2245 | `[-7.0666, -22.8675, 6.8794]` | `[0.7618, -0.1423, 1.6736]` | False | **False** |
| `StallGate` | 0.785 | `[0.03, 0.0, 0.065]` | 0.9934 | `[0.2119, 0.1391, 0.2849]` | 0.1429 | `[-11.1685, -25.4179, 0.7439]` | `[0.4395, -0.0844, 0.9986]` | False | **False** |

补充 `ContactGate`：d_succ 对 base 95%CI `[-0.015, -0.065, 0.035]`、对 CBF_t0 Δsucc 95%CI `[0.015, -0.06, 0.09]`、d_FTI 95%CI `[-7.0666, -20.6194, 5.1584]`、d_MS 95%CI `[0.7618, -0.0425, 1.5648]`；`unswitched_n=8`、easy 严格 I=0 保护占比 `0.0464`、`fti_sig_vs_base=False`、`ms_ni_ok_vs_base=False`。

补充 `StallGate`：d_succ 对 base 95%CI `[0.03, 0.005, 0.06]`、对 CBF_t0 Δsucc 95%CI `[0.06, -0.015, 0.135]`、d_FTI 95%CI `[-11.1685, -23.1666, -0.7401]`、d_MS 95%CI `[0.4395, -0.0198, 0.934]`；`unswitched_n=0`、easy 严格 I=0 保护占比 `0.9139`、`fti_sig_vs_base=False`、`ms_ni_ok_vs_base=False`。

## 3. 按 5 个底座策略种子（ps）分层（描述性，防单簇绑架）

| ps | n | base succ | CBF_t0 succ | ContactGate succ (Δbase / sw率) | StallGate succ (Δbase / sw率) |
|---|---|---|---|---|---|
| ps=1 | 40 | 0.775 | 0.8 | 0.675 (-0.100 / 1.00) | 0.775 (+0.000 / 1.00) |
| ps=2 | 40 | 0.675 | 0.75 | 0.75 (+0.075 / 0.97) | 0.725 (+0.050 / 1.00) |
| ps=3 | 40 | 0.7 | 0.65 | 0.725 (+0.025 / 1.00) | 0.75 (+0.050 / 1.00) |
| ps=4 | 40 | 0.9 | 0.725 | 0.85 (-0.050 / 0.90) | 0.9 (+0.000 / 1.00) |
| ps=5 | 40 | 0.725 | 0.7 | 0.7 (-0.025 / 0.93) | 0.775 (+0.050 / 1.00) |

## 4. 预注册裁决汇总

- `pareto_ok_candidates` = `[]`；仅过第 1 步成功率门候选 = `[]`；`recommended_next_stage_candidate` = `None`（仅内部下一步推荐标签，`auto_run_new_sim=False`，不自动碰 dev/sealed）。
- `w_key` = **`easy_protection_only_no_sig_succ_gain`**

> 无候选过第 1 步成功率显著增益门，但有候选 easy_ret 达到 0.94 下限。如实报告易保留但成功率增益未显著，供内部判断门触发是否过晚/过少，不触碰 dev/sealed。


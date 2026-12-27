# 稀疏物理停滞门 PhaseStallGate 4 臂不早停预注册报告（2026-12-27 18:07:22）

## 0. 强制元字段与协议核验

| 字段 | 值 |
|---|---|
| `study_type` | `pre_registered_pure_training_4arm_nonstop_sparse_phase_stall_gate_single_confirmatory` |
| `seed_segment` | `763400-763599 (fresh zero-exposure segment, n=200, ps 40 each; offset +10mm; verified 0 overlap with all prior ep_seed)` |
| `dev_exposure_count` | `0 new dev simulations (dev 79500-79599 and sealed 81000-81199 both untouched)` |
| `determinism_mode` | `same_proc_cublas_locked_shared_base_dp_full_closed_loop_nonstop_400_steps` |
| `code_and_ckpt_sha256_16` | `{"run": "0ea276a180c1181b", "core": "cae870e80c849237", "analyze": "7deef849312570b4", "base_dp_ckpt": "e4b391aedc33e8a9"}` |
| `metric_scope` | `{"horizon": "100 chunks (400 steps) NO early stop in all 4 arms; success=cumulative is_success latch; oe_fti/oe_ms_peak over full fixed 400 steps; all arms raw predict_diffused without adm15", "gate_rules": {"gate_constants": {"K_MIN_STALL": 20, "W_STALL": 8, "F_STALL": 2.0, "Z_RANGE_STALL": 0.015, "TIMER_K": 20, "EASY_RET_FLOOR": 0.94, "MS_NI_DELTA": 0.5}, "phase_stall_gate": "ONLY confirmatory candidate: switch latched at start of chunk ci iff ci>=20 and mean f_mean (index 3, N) of last 8 completed chunks >=2.0 and (max(eef_z)-min(eef_z)) (index 1, m) of last 8 completed chunks <=0.015; NO timeout fallback; gate never reads is_success/succeeded (index 4)"}, "timer20_reference_arm": "non-confirmatory descriptive timer reference: baseline for ci<20, latches to CBF at ci>=20 unconditionally (pure chunk index, no is_success oracle); mirrors PT V1 timing on same seeds", "primary_fixed_sequence_M1": "ONE confirmatory candidate (M=1) -> fixed-sequence gatekeeping at FWER alpha=0.05 with plain 95% CIs (B=10000, boot_seed=20261228). Step1: d_succ(PhaseStallGate - baseline) 95% CI lo > 0. Step2 (tested ONLY if Step1 rejects null, hence no alpha inflation): on observed baseline-easy subset, paired d_easy_ret(PhaseStallGate - CBF_t0) 95% CI lo > 0 (bootstrap over fixed n_easy subset with separate rng stream seed=BOOT_SEED+1) AND easy_ret point >=0.94. Subset CI conditions on observed baseline-easy set.", "secondary_metrics": "secondary (non-gate-changing) flags: FTI reduction (d_fti 95% CI upper<0), MS_peak non-inferiority (d_ms 95% CI upper<+0.5N); hard_rec Wilson95, switch_rate/unswitched_n/easy_strict_i0_protected_frac, descriptive contrasts vs Timer20 and CBF_t0, 5 policy_seed cluster breakdown", "legacy_g123_not_used": "Claude-version G1 adm15+0.05 point gate and G3 full-horizon MS_peak CI<0 gate are retired; PT and PG historical verdicts remain archived unchanged", "offline_calibration_disclosure": "Gate constants selected BEFORE touching any new seed data by pure-CPU replay of trigger rules on three old completed baseline trajectory sets (PG 763200-763399 +10mm nonstop n=200; CBFF 761600-761849 +10mm early-stop prefix n=250; CBFF-P15 762000-762249 +15mm early-stop prefix n=250), documented in gate_design_offline_check.json. Replay estimates trigger rate/I=0 protection only, NOT closed-loop post-switch recovery.", "force_caliber_disclosure": "oe_* from corrected EnvForceExtractor obj×(peg∪env) contact force; differs from CBF training penalty on gripper cfrc_ext>400N"}` |
| `falsification_rule` | `{"confirmatory_candidates": ["PhaseStallGate"], "pass_primary_pareto": false, "recommended_next_stage_candidate": null, "w_key": "easy_protection_only_no_sig_succ_gain", "auto_run_new_sim": false, "requires_user_approval_for_followup": true, "dev_and_sealed_untouched": true, "wording": "PhaseStallGate 未过第 1 步成功率显著增益门，但 easy_ret 达到 0.94 下限。如实报告易保留但成功率增益未达 95% CI 显著，不触碰 dev/sealed。"}` |

- PREREG mtime 未改动：`True`；全部 200 行 4 臂 400 步无 NaN；从 JSONL 逐 chunk 记录离线复算 PhaseStallGate 与 Timer20 的 `switch_ci` 与日志完全一致；PhaseStallGate 未切换局 I=0（含 chunks 全等）违例 0，已切换局前 `switch_ci` chunk 与 baseline 不一致数 0，Timer20 前 20 chunk 不一致数 0。
- baseline succ=0.7350（n_easy=147, n_hard=53）；CBF_t0 succ=0.7900、easy_ret=0.8639、hard_rec=0.5849；Timer20（描述性参照）succ=0.7500、easy_ret=0.9184、hard_rec=0.283。

## 1. 四臂总体表现

| 臂 | succ | easy_ret（对 base easy） | hard_rec | FTI 均值 | MS 均值 | 切换率 | 切换 chunk 中位数 |
|---|---|---|---|---|---|---|---|
| `baseline` | 0.7350 | 1.0 | 0.0 | 52.07 | 8.541 | None | None |
| `CBF_t0` | 0.7900 | 0.8639 | 0.5849 | 36.10 | 8.384 | None | None |
| `PhaseStallGate` | 0.7400 | 0.9592 | 0.1321 | 52.13 | 9.066 | 0.35 | 30.5 |
| `Timer20` | 0.7500 | 0.9184 | 0.283 | 47.81 | 8.216 | 1.0 | 20.0 |

## 2. 唯一确证候选层级固定顺序主门裁决（M=1，每步 95% CI，FWER α=0.05）

| 候选 | succ_total | d_succ 对 base [95% CI] | easy_ret | 对 CBF_t0 的 d_easy（base-easy 子集 [95% CI]） | hard_rec | d_FTI [95% CI] | d_MS [95% CI] | Step1 succ | pass_primary_pareto |
|---|---|---|---|---|---|---|---|---|---|
| `PhaseStallGate` | 0.740 | `[0.005, -0.03, 0.04]` | 0.9592 | `[0.0952, 0.034, 0.1565]` | 0.1321 | `[0.0639, -12.7653, 13.2703]` | `[0.5247, -0.0097, 1.2586]` | False | **False** |

补充 `PhaseStallGate`：d_succ 对 CBF_t0 95%CI `[-0.05, -0.115, 0.02]`、对 Timer20 Δsucc 95%CI `[-0.01, -0.06, 0.035]`；`unswitched_n=130`、easy 严格 I=0 保护占比 `0.8571`、`fti_sig_vs_base=False`（次级）、`ms_ni_ok_vs_base=False`（次级）。

### 预注册参照对比（描述性，不作确证 PASS 声明）

- `Timer20 − baseline` Δsucc 95%CI `[0.015, -0.035, 0.065]`、ΔFTI 95%CI `[-4.2604, -16.9538, 8.0691]`。
- `CBF_t0 − baseline` Δsucc 95%CI `[0.055, -0.015, 0.125]`、ΔFTI 95%CI `[-15.9719, -36.1143, 4.0571]`。

## 3. 按 5 个底座策略种子（ps）分层（描述性，防单簇绑架）

| ps | n | base succ | CBF_t0 succ | PhaseStallGate succ (Δbase / sw率) | Timer20 succ (Δbase / sw率) |
|---|---|---|---|---|---|
| ps=1 | 40 | 0.775 | 0.8 | 0.775 (+0.000 / 0.33) | 0.8 (+0.025 / 1.00) |
| ps=2 | 40 | 0.6 | 0.85 | 0.625 (+0.025 / 0.40) | 0.7 (+0.100 / 1.00) |
| ps=3 | 40 | 0.775 | 0.8 | 0.725 (-0.050 / 0.35) | 0.775 (+0.000 / 1.00) |
| ps=4 | 40 | 0.8 | 0.825 | 0.85 (+0.050 / 0.38) | 0.8 (+0.000 / 1.00) |
| ps=5 | 40 | 0.725 | 0.675 | 0.725 (+0.000 / 0.30) | 0.675 (-0.050 / 1.00) |

## 4. 预注册裁决汇总

- `pass_primary_pareto` = `False`；`recommended_next_stage_candidate` = `None`（仅内部下一步推荐标签，`auto_run_new_sim=False`，不自动碰 dev/sealed）。
- `w_key` = **`easy_protection_only_no_sig_succ_gain`**

> PhaseStallGate 未过第 1 步成功率显著增益门，但 easy_ret 达到 0.94 下限。如实报告易保留但成功率增益未达 95% CI 显著，不触碰 dev/sealed。


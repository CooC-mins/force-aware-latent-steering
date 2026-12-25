#!/usr/bin/env python3
"""W4：腕力传感器闭环消融统计与正式报告（纯离线读冻结文件，7 元字段齐全）。"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wrist_exp_core import (EVAL_SEED0, EVAL_N, POSTK_METRIC_START, ACT, DT, ALL_ARMS, GATE_ARMS,
                            BONF_ALPHA, M_ARMS, LO_Q, HI_Q, EASY_RET_GATE, CLF_SHA16_EXPECTED)

B = 10000
BOOT_SEED = 20261223

OUTCOME_WORDING = {
    "both_R1c_and_R2_pass": "两种适配路线（R1c 仅训练段仿射校准+冻结分类器权重、R2 腕力特征重训）均在 realistic 腕力噪声/残余零偏/50ms 延迟下达到 easy 保留与 FTI/力率双降载门：支撑 GateSearch 门控机制对非理想腕力传感具有可部署鲁棒性。",
    "only_R1c_pass": "仅 R1c（不重训分类器权重、仅仿射尺度校准）过门而 R2 未过：支持用极低成本尺度校准将冻结门控迁移到非理想腕力传感，但重训路线在本样本量下未同时达标；结论限定于 R1c 适配路径。",
    "only_R2_pass": "仅 R2（训练段腕力特征重训）过门而 R1c 未过：说明腕力传感下门控需要基于腕力数据重新学习决策边界（仅尺度校准不足），结论限定于 R2 适配路径。",
    "neither_pass": "R1c 与 R2 均未同时达到 easy 保留与 FTI/力率双降载主门：如实报告为传感非理想下门控鲁棒性的负结果边界，论文须收缩 GateSearch 安全哨兵在非理想腕力传感下的宣称（即使保留 exact-force 降载结论）。",
}


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def ci3(d, idx):
    d = np.asarray(d, dtype=np.float64)
    m = d[idx].mean(axis=1)
    return [round(float(d.mean()), 4), round(float(np.percentile(m, LO_Q)), 4), round(float(np.percentile(m, HI_Q)), 4)]


def ci3_95(d, idx):
    d = np.asarray(d, dtype=np.float64)
    m = d[idx].mean(axis=1)
    return [round(float(d.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def force_rate(ep):
    return float(ep["oe_fti"]) / (int(ep["n_chunks"]) * ACT * DT)


def main():
    if "--self-test" in sys.argv:
        idx = np.random.default_rng(1).integers(0, 30, size=(500, 30))
        assert ci3(np.full(30, -2.0), idx) == [-2.0, -2.0, -2.0]
        print("WRIST ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(f"{HERE}/wrist_eval_episodes.jsonl")]
    meta = json.load(open(f"{HERE}/wrist_eval_meta.json"))
    r2_cfg = json.load(open(f"{HERE}/wrist_r2_config.json"))
    stress = json.load(open(f"{HERE}/wrist_offline_stress.json"))

    assert len(rows) == EVAL_N, f"rows {len(rows)} != {EVAL_N}"
    assert sorted(r["ep_seed"] for r in rows) == list(range(EVAL_SEED0, EVAL_SEED0 + EVAL_N))
    prereg_mtime = os.path.getmtime(os.path.join(HERE, "PREREG_WRIST.md"))
    prereg_ok = abs(prereg_mtime - float(meta["prereg_mtime_epoch"])) < 1e-3
    assert prereg_ok, "PREREG_WRIST.md modified after formal start"
    models_before_loop = float(meta["w2_config_mtime_epoch"]) < float(meta["created_ts"]) and float(r2_cfg["created_ts"]) < float(meta["created_ts"])
    assert models_before_loop, "frozen models not frozen before closed-loop data start"

    rng = np.random.default_rng(BOOT_SEED)
    n = len(rows)
    idx = rng.integers(0, n, size=(B, n))

    base_easy = np.array([bool(r["Baseline"]["success"]) for r in rows])
    hard = ~base_easy
    n_easy, n_hard = int(base_easy.sum()), int(hard.sum())

    out_arms = {}
    for arm in GATE_ARMS:
        eps = [r[arm] for r in rows]
        base_eps = [r["Baseline"] for r in rows]
        flag = np.array([bool(e["flagged"]) for e in eps])
        easy_ret = float(sum(bool(e["success"]) for e, em in zip(eps, base_easy) if em) / n_easy) if n_easy else 0.0
        d_fti = ci3([float(e["oe_fti"]) - float(b["oe_fti"]) for e, b in zip(eps, base_eps)], idx)
        d_rate = ci3([force_rate(e) - force_rate(b) for e, b in zip(eps, base_eps)], idx)
        d_ms_pk = ci3([float(e["oe_ms_postK_peak"]) - float(b["oe_ms_postK_peak"]) for e, b in zip(eps, base_eps)], idx)
        # 与 Exact-GS 的配对衰减差（普通 95% CI 描述）
        ex_eps = [r["Exact-GS"] for r in rows]
        d_fti_vs_ex = ci3_95([float(e["oe_fti"]) - float(x["oe_fti"]) for e, x in zip(eps, ex_eps)], idx)
        d_rate_vs_ex = ci3_95([force_rate(e) - force_rate(x) for e, x in zip(eps, ex_eps)], idx)

        unflag_mis = sum(
            1 for e, r in zip(eps, rows) if not e["flagged"] and r[f"{arm}_unflagged_bitwise_equal"] is not True)
        pass_arm = bool(easy_ret >= EASY_RET_GATE and d_fti[2] < 0 and d_rate[2] < 0)
        out_arms[arm] = dict(
            gate_K=int(eps[0]["gate_K"]), gate_tau=float(eps[0]["gate_tau"]),
            succ_total=round(sum(bool(e["success"]) for e in eps) / n, 4),
            easy_ret=round(easy_ret, 4),
            n_flagged=int(flag.sum()), n_flag_hard=int((flag & hard).sum()), n_flag_easy=int((flag & base_easy).sum()),
            hard_recall_flagged=round(float((flag & hard).sum() / n_hard), 4) if n_hard else None,
            easy_fpr_flagged=round(float((flag & base_easy).sum() / n_easy), 4) if n_easy else None,
            d_fti_bonf975=d_fti, d_rate_bonf975=d_rate, d_ms_postK_bonf975=d_ms_pk,
            d_fti_vs_ExactGS_ci95=d_fti_vs_ex, d_rate_vs_ExactGS_ci95=d_rate_vs_ex,
            unflagged_mismatch_count=int(unflag_mis),
            max_preK_z_diff=round(max(float(r[f"{arm}_preK_max_z_diff"]) for r in rows), 12),
            pass_wrist_safety=pass_arm,
        )

    r1c_ok = out_arms["R1c"]["pass_wrist_safety"]
    r2_ok = out_arms["R2"]["pass_wrist_safety"]
    outcome = ("both_R1c_and_R2_pass" if r1c_ok and r2_ok else
               "only_R1c_pass" if r1c_ok else "only_R2_pass" if r2_ok else "neither_pass")

    base_summary = dict(succ_total=round(float(base_easy.mean()), 4), n_easy_base=n_easy, n_hard_base=n_hard,
                        fti_mean=round(float(np.mean([float(r["Baseline"]["oe_fti"]) for r in rows])), 3))

    analysis = dict(
        created=time.strftime("%F %T"),
        # 七个强制元字段
        study_type="confirmatory_pre_registered_wrist_sensor_triage_robustness",
        seed_segment=f"{EVAL_SEED0}-{EVAL_SEED0+EVAL_N-1} (offset_dx=+0.01, n=200, 40/ps), W1 train 760000-760499",
        dev_exposure_count="0 new dev simulations (79500-79599 untouched)",
        determinism_mode="same_proc_cublas_locked",
        code_and_ckpt_sha256_16=dict(run=meta["script_sha256_16"], analyze=sha16(os.path.abspath(__file__)),
                                    frozen_exact_clf=CLF_SHA16_EXPECTED, wrist_r2_clf=r2_cfg["wrist_clf_sha256_16"],
                                    affine_calib=r2_cfg["affine_calib_sha256_16"], r2_config=meta["frozen_models"]["r2_cfg_sha"]),
        metric_scope=dict(primary="per wrist arm pass_wrist_safety: easy_ret>=0.92 & paired d_fti & d_rate Bonferroni(M=2) 97.5% CI upper<0 vs Baseline",
                          windows=f"oe_ms_postK_peak fixed ci>={POSTK_METRIC_START}; force_rate=oe_fti/(n_chunks*ACT*DT)",
                          scope_note="所有门控臂导纳滤波输入统一用 exact fx.read() 以隔离门控特征单变量；全部物理力真值 oe_* 由 corrected EnvForceExtractor 采集；离线 R1 裸喂表为训练人口非 OOF 压力描述"),
        falsification_rule=dict(outcome_labels_pre_specified=OUTCOME_WORDING, outcome_assigned=outcome,
                                wording_assigned=OUTCOME_WORDING[outcome]),
        prereg_mtime_epoch=meta["prereg_mtime_epoch"], prereg_unmodified_since_start=bool(prereg_ok),
        frozen_models_before_closed_loop=bool(models_before_loop),
        primary_bonf_ci_pct=[round(LO_Q, 3), round(HI_Q, 3)], B=B, boot_seed=BOOT_SEED,
        baseline_summary=base_summary, arms=out_arms, offline_stress_R1=stress,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(f"{HERE}/wrist_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    md = [f"# Gap 3 腕力传感器非理想消融正式报告（{analysis['created']}）", "",
          "## 0. 预注册与审计元数据", "",
          f"- `study_type`：`{analysis['study_type']}`",
          f"- PREREG 先于数据且未改动：`{analysis['prereg_unmodified_since_start']}`；W2 模型冻结先于闭环数据：`{analysis['frozen_models_before_closed_loop']}`",
          f"- `seed_segment`：`{analysis['seed_segment']}`；`dev_exposure_count`：`{analysis['dev_exposure_count']}`",
          f"- `determinism_mode`：`{analysis['determinism_mode']}`",
          f"- 口径披露：{analysis['metric_scope']['scope_note']}", "",
          "## 1. 闭环主结果（每腕力臂 Bonferroni M=2 校正 97.5% CI）", "",
          f"Baseline（n=200）：succ={base_summary['succ_total']:.4f}，baseline easy={n_easy}、hard={n_hard}。", "",
          "| 臂 | K/τ | succ_total | easy 保留(≥0.92) | 标记 hard 召回 / easy FPR | ΔFTI [Bonf97.5 CI] vs Base | 力率差 [Bonf97.5 CI] vs Base | post-K ΔMS [CI] | 未标记违例 | 单臂主门 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in GATE_ARMS:
        a = out_arms[arm]
        md.append(f"| `{arm}` | {a['gate_K']}/{a['gate_tau']} | {a['succ_total']:.4f} | {a['easy_ret']:.4f} | "
                  f"{a['hard_recall_flagged']} / {a['easy_fpr_flagged']} | {a['d_fti_bonf975']} | {a['d_rate_bonf975']} | "
                  f"{a['d_ms_postK_bonf975']} | {a['unflagged_mismatch_count']} | **{a['pass_wrist_safety']}** |")
    md += ["", f"## 2. 预注册总裁决：`{outcome}`", "", f"> {OUTCOME_WORDING[outcome]}", "",
           "## 3. 附：训练人口离线力特征压力表（R1 裸喂失配与 R1c 校准效果描述，非 OOF）", "",
           f"- 冻结分类器在训练人口精确力特征上：{stress['exact_in_train_pop']}，mean p_fail={stress['mean_p_fail_exact']}",
           f"- 直接裸喂原始腕力特征（R1 压力测试）：{stress['R1_raw_wrist_in_train_pop']}，mean p_fail={stress['mean_p_fail_raw_wrist']}",
           f"- R1c 仿射尺度校准后喂同一冻结权重：{stress['R1c_affine_calibrated_wrist_in_train_pop']}，mean p_fail={stress['mean_p_fail_r1c']}",
           "",
           "封箱段 `81000–81199` 全程未触碰；本实验不涉及在线潜搜索变体迭代。"]
    open(f"{HERE}/WRIST_ABLATION_REPORT.md", "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(outcome=outcome, pass_arms={a: out_arms[a]["pass_wrist_safety"] for a in GATE_ARMS}), indent=2), flush=True)
    print("WRIST_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()

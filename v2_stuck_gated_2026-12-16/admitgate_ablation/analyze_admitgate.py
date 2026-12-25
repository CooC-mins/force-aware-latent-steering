#!/usr/bin/env python3
"""AdmitGate 消融统计分析：直接回答 FTI 降载来自门控+导纳还是随机 w（数字全部由冻结 JSONL 生成）。"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from admitgate_core import (SEED0, N_EPISODES, BLOCK_NAME, ARMS, BONF_ALPHA, M_CO_PRIMARY, LO_Q, HI_Q,
                            EASY_RET_GATE, pass_safety_gate, force_rate)

B = 10000
BOOT_SEED = 20261223

ATTRIBUTION_RULES = dict(
    random_w_not_necessary_for_fti="AdmitGate 过主安全门，且 AdmitGate−GS 配对 ΔFTI 的 95% CI 上界<=0（单边非劣方向成立）：支撑门控+导纳本身即可实现安全降载，随机 w 非必需。",
    gs_fti_significantly_lower_than_admit="AdmitGate 过主安全门，但 AdmitGate−GS 的 ΔFTI 95% CI 下界>0（含随机 w 的 GS 其 FTI 显著更低）：随机 w 在导纳之外对进一步降载有额外贡献，不可省略。",
    admit_fti_indistinguishable_from_gs="AdmitGate 过主安全门，但 AdmitGate−GS 的 ΔFTI 95% CI 跨 0（统计上两臂 FTI 不可区分；不显著≠等价，只说明本样本未检出两者 FTI 差异，而无随机 w 的 AdmitGate 自身已过安全门）。",
    admit_gate_not_passing_primary="AdmitGate 未通过预注册主安全门（easy_ret>=0.92 或 d_fti/d_rate CI 上界未<0），不作‘无随机 w 即可安全降载’宣称；如实报告其 CI 与 GS 对照作边界证据。",
)


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def ci_pt(d, idx, qlo, qhi):
    d = np.asarray(d, dtype=np.float64)
    m = d[idx].mean(axis=1)
    return dict(pt=round(float(d.mean()), 4), ci=[round(float(np.percentile(m, qlo)), 4), round(float(np.percentile(m, qhi)), 4)])


def summarize_arm(rows, key, base_easy):
    eps = [r[key] for r in rows]
    n = len(rows)
    en = int(base_easy.sum())
    es = sum(bool(e["success"]) for e, em in zip(eps, base_easy) if em)
    hard = ~base_easy
    hn = int(hard.sum())
    flag = np.array([bool(e["flagged"]) for e in eps])
    return dict(
        n=n, succ_total=round(sum(bool(e["success"]) for e in eps) / n, 4), easy_ret=round(es / en, 4) if en else None,
        n_flagged=int(flag.sum()), n_flag_hard=int((flag & hard).sum()), n_flag_easy=int((flag & base_easy).sum()),
        hard_recall_flagged=round(float((flag & hard).sum() / hn), 4) if hn else None,
        easy_fpr_flagged=round(float((flag & base_easy).sum() / en), 4) if en else None,
        fti_mean=round(float(np.mean([float(e["oe_fti"]) for e in eps])), 3),
        rate_mean=round(float(np.mean([force_rate(e) for e in eps])), 4),
        max_n_w_inject=int(max(int(e["n_w_inject"]) for e in eps)),
    )


def main():
    if "--self-test" in sys.argv:
        idx = np.random.default_rng(0).integers(0, 10, size=(100, 10))
        c = ci_pt(np.full(10, -3.0), idx, LO_Q, HI_Q)
        assert c["pt"] == -3.0 and c["ci"] == [-3.0, -3.0]
        assert len(ATTRIBUTION_RULES) == 4
        print("ADMITGATE ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(f"{HERE}/admitgate_episodes.jsonl")]
    meta = json.load(open(f"{HERE}/admitgate_meta.json"))
    assert len(rows) == N_EPISODES and sorted(r["ep_seed"] for r in rows) == list(range(SEED0, SEED0 + N_EPISODES))
    assert all(r["block"] == BLOCK_NAME for r in rows)
    prereg_mtime_now = os.path.getmtime(os.path.join(HERE, "PREREG_ADMITGATE.md"))
    prereg_ok = abs(prereg_mtime_now - float(meta["prereg_mtime_epoch"])) < 1e-3
    assert prereg_ok, "PREREG_ADMITGATE modified after start"

    # 铁律机器核验：Baseline 与 AdmitGate 全程潜随机 w 注入数必须恒为 0
    n_w_inject_admit_max = max(int(r["System-AdmitGate"]["n_w_inject"]) for r in rows)
    n_w_inject_base_max = max(int(r["System-Baseline"]["n_w_inject"]) for r in rows)
    assert n_w_inject_admit_max == 0 and n_w_inject_base_max == 0, "STOP-LOSS VIOLATION: w injected into AdmitGate/Baseline!"

    rng = np.random.default_rng(BOOT_SEED)
    n = len(rows)
    idx = rng.integers(0, n, size=(B, n))

    base_easy = np.array([bool(r["System-Baseline"]["success"]) for r in rows])
    summaries = {sk: summarize_arm(rows, sk, base_easy) for sk in ARMS}

    comps = {}
    passes = {}
    for sk, short in [("System-AdmitGate", "admit"), ("System-GS", "gs")]:
        d_fti_arr = np.array([float(r[sk]["oe_fti"]) - float(r["System-Baseline"]["oe_fti"]) for r in rows])
        d_rate_arr = np.array([force_rate(r[sk]) - force_rate(r["System-Baseline"]) for r in rows])
        f_c = ci_pt(d_fti_arr, idx, LO_Q, HI_Q)
        r_c = ci_pt(d_rate_arr, idx, LO_Q, HI_Q)
        comps[f"d_fti_{short}_minus_base"] = f_c
        comps[f"d_rate_{short}_minus_base"] = r_c
        comps[f"d_fti95_{short}_minus_base"] = ci_pt(d_fti_arr, idx, 2.5, 97.5)
        comps[f"d_rate95_{short}_minus_base"] = ci_pt(d_rate_arr, idx, 2.5, 97.5)
        passes[f"{short}_pass_safety"] = pass_safety_gate(summaries[sk]["easy_ret"], f_c["ci"], r_c["ci"])

    # 头对头配对差：AdmitGate - GS（普通 95% CI 用于预注册归因裁决；同时报 Bonf97.5 CI）
    dfti_a_g = ci_pt([float(r["System-AdmitGate"]["oe_fti"]) - float(r["System-GS"]["oe_fti"]) for r in rows], idx, LO_Q, HI_Q)
    drate_a_g = ci_pt([force_rate(r["System-AdmitGate"]) - force_rate(r["System-GS"]) for r in rows], idx, LO_Q, HI_Q)
    dfti95_a_g = ci_pt([float(r["System-AdmitGate"]["oe_fti"]) - float(r["System-GS"]["oe_fti"]) for r in rows], idx, 2.5, 97.5)
    drate95_a_g = ci_pt([force_rate(r["System-AdmitGate"]) - force_rate(r["System-GS"]) for r in rows], idx, 2.5, 97.5)

    lo95, hi95 = dfti95_a_g["ci"]
    if not passes["admit_pass_safety"]:
        w_verdict = "admit_gate_not_passing_primary"
    elif hi95 <= 0.0:
        w_verdict = "random_w_not_necessary_for_fti"
    elif lo95 > 0.0:
        w_verdict = "gs_fti_significantly_lower_than_admit"
    else:
        w_verdict = "admit_fti_indistinguishable_from_gs"

    proto = dict(
        unflag_admit_mismatch_count=int(sum(1 for r in rows if not r["admit_flagged"] and r["unflag_admit_bitwise_equal"] is not True)),
        unflag_gs_mismatch_count=int(sum(1 for r in rows if not r["gs_flagged"] and r["unflag_gs_bitwise_equal"] is not True)),
        flag_decision_mismatch_count=int(sum(1 for r in rows if not r["flag_decision_same"])),
        max_preK_z_diff=round(max(float(r["preK_max_z_diff"]) for r in rows), 12),
        max_n_w_inject_admit=n_w_inject_admit_max, max_n_w_inject_baseline=n_w_inject_base_max,
    )
    iut_both_pass = bool(passes["admit_pass_safety"] and passes["gs_pass_safety"])

    analysis = dict(
        created=time.strftime("%F %T"),
        # 七个强制元字段
        study_type="confirmatory_pre_registered_mechanistic_ablation_of_random_w_in_triage",
        seed_segment=f"{SEED0}-{SEED0+N_EPISODES-1} (offset_dx=+0.01, n=250, 50/ps)",
        dev_exposure_count="0 new dev simulations (79500-79599 untouched)",
        determinism_mode="same_proc_cublas_locked",
        code_and_ckpt_sha256_16=dict(run=meta["script_sha256_16"], core=meta["core_sha256_16"],
                                    analyze=sha16(os.path.abspath(__file__)), gate_clf=meta["gate_clf_sha256_16"]),
        metric_scope=dict(primary="per-arm co-primary IUT (Bonferroni M=2 97.5% CI): easy_ret>=0.92 & d_fti upper<0 & d_rate upper<0 vs Baseline",
                          head_to_head="AdmitGate-GS paired diff with ordinary 95% CI (and Bonf 97.5% CI reported) for pre-specified random-w attribution rule",
                          explicit_non_goal="NO success-rate promotion gate (no G2 chasing; AdmitGate has zero latent w injection verified by n_w_inject==0 on all rows)"),
        falsification_rule=dict(outcome_fields_pre_specified=["admit_pass_safety", "gs_pass_safety", "w_attribution_verdict"],
                                attribution_wording=ATTRIBUTION_RULES,
                                assigned=dict(admit_pass_safety=passes["admit_pass_safety"], gs_pass_safety=passes["gs_pass_safety"],
                                              w_attribution_verdict=w_verdict, wording=ATTRIBUTION_RULES[w_verdict])),
        prereg_mtime_epoch=meta["prereg_mtime_epoch"], prereg_unmodified_since_start=bool(prereg_ok),
        prereg_before_formal_data=bool(meta["prereg_mtime_epoch"] < meta["created_ts"]),
        bonf_ci_pct=[round(LO_Q, 3), round(HI_Q, 3)], B=B, boot_seed=BOOT_SEED,
        arms=summaries, comparisons=comps, head_to_head_admit_minus_gs=dict(d_fti_bonf975=dfti_a_g, d_rate_bonf975=drate_a_g,
                                                                        d_fti_ci95=dfti95_a_g, d_rate_ci95=drate95_a_g),
        iut_both_safety_pass=iut_both_pass, protocol_checks=proto,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(f"{HERE}/admitgate_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    md = [f"# AdmitGate（选择性导纳、无随机 w）vs GateSearch vs Baseline 消融正式报告（{analysis['created']}）", "",
          "## 0. 预注册与协议核验", "",
          f"- PREREG 先于数据且启动后未改动：`{analysis['prereg_before_formal_data']}` / `{analysis['prereg_unmodified_since_start']}`",
          f"- `seed_segment`：`{analysis['seed_segment']}`；`dev_exposure_count`：0；`determinism_mode`：`same_proc_cublas_locked`",
          f"- **无随机 w 铁证**：全部 {n} 局 `System-AdmitGate` 与 `System-Baseline` 的 `n_w_inject` 最大值 = **{proto['max_n_w_inject_admit']} / {proto['max_n_w_inject_baseline']}**（硬断言通过）。",
          f"- 协议自检：{json.dumps(proto, ensure_ascii=False)}", "",
          "## 1. 三臂表现（n=250）", "",
          "| 系统 | succ_total | easy 保留 | hard 召回 / easy FPR | FTI 均值 | 力率均值 | max n_w_inject |", "|---|---|---|---|---|---|---|"]
    for sk in ARMS:
        s = summaries[sk]
        md.append(f"| `{sk}` | {s['succ_total']:.4f} | {s['easy_ret']:.4f} | {s['hard_recall_flagged']} / {s['easy_fpr_flagged']} | {s['fti_mean']:.2f} | {s['rate_mean']:.3f} | {s['max_n_w_inject']} |")
    md += ["", "## 2. 主门（各自对 Baseline 的 Bonferroni M=2 97.5% CI IUT）与随机 w 归因", "",
           f"- `admit_pass_safety` = **{passes['admit_pass_safety']}**（ΔFTI {comps['d_fti_admit_minus_base']['pt']} CI {comps['d_fti_admit_minus_base']['ci']}；力率 {comps['d_rate_admit_minus_base']['pt']} CI {comps['d_rate_admit_minus_base']['ci']}；easy {summaries['System-AdmitGate']['easy_ret']}）",
           f"- `gs_pass_safety` = **{passes['gs_pass_safety']}**（ΔFTI {comps['d_fti_gs_minus_base']['pt']} CI {comps['d_fti_gs_minus_base']['ci']}；力率 {comps['d_rate_gs_minus_base']['pt']} CI {comps['d_rate_gs_minus_base']['ci']}；easy {summaries['System-GS']['easy_ret']}）",
           f"- `iut_both_safety_pass` = `{iut_both_pass}`",
           f"- 头对头 `AdmitGate - GS`：ΔFTI 95%CI `{dfti95_a_g['ci']}`（点差 {dfti95_a_g['pt']}），Δrate 95%CI `{drate95_a_g['ci']}`", "",
           f"### 随机 w 归因裁决：`{w_verdict}`", "", f"> {ATTRIBUTION_RULES[w_verdict]}", "",
           "封箱段 `81000–81199` 全程未触碰；本实验完全不含潜随机探索臂，不设成功率提升门。"]
    open(f"{HERE}/ADMITGATE_REPORT.md", "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(passes=passes, w_verdict=w_verdict, iut_both=iut_both_pass), indent=2, ensure_ascii=False), flush=True)
    print("ADMITGATE_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()

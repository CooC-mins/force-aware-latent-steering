#!/usr/bin/env python3
"""CBF 三系统对照统计与正式报告生成（纯离线读冻结 JSONL/JSON，数字全部由脚本格式化生成）。"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cbf_p15_core import (K, SEED0, N_EPISODES, BLOCK_NAME, POLICY_SEEDS, ARMS,
                              BONF_ALPHA, M_PRIMARY, LO_Q, HI_Q, classify_branch, succ_at, force_rate)

B = 10000
BOOT_SEED = 20261223

BRANCH_WORDING = {
    "branchB_cbf_comprehensive_advantage": "CBF（力惩罚微调）在本协议下同时取得相对 baseline 的显著成功率提升与 FTI/力率双降载，且 FTI/力率优于 GateSearch 系统：若策略允许重训微调，训练期奖励塑形是本任务强效基线；GateSearch 定位须严格收束到权重不可重训/奖励不可改的黑盒场景。",
    "branchA_success_vs_load_complementarity": "CBF 显著提升成功率但未显著双降载（FTI/力率未同时 CI<0），而 GateSearch 系统保持显著 FTI 与力率双降载：支撑“奖励塑形优化最终成败、推理期早判门控专注接触力负荷削减”的机制互补叙事。",
    "branchC_cbf_succ_adv_not_replicated_gs_load_stable": "CBF 在 +10mm 新协议下未复现相对 baseline 的显著成功率优势，而 GateSearch 保持稳定 FTI/力率降载：支持训练期力惩罚效果随卡阻偏移工况变化，零重训推理期哨兵具跨工况稳健性。",
    "mixed_or_indeterminate_report_all_ci": "结果落入预注册混合/未明确分档区间：不强行套叙事，如实报告全部配对 CI、条件转移表与按 5 策略簇分布，仅陈述区间估计直接支持的结论。",
}


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def ci_dict(d, idx):
    d = np.asarray(d, dtype=np.float64)
    m = d[idx].mean(axis=1)
    return {"pt": round(float(d.mean()), 4),
            "bonf_ci": [round(float(np.percentile(m, LO_Q)), 4), round(float(np.percentile(m, HI_Q)), 4)],
            "ci95": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]}


def build_branch_inputs(c, gs_f_b, cbf_f_b):
    cbf_succ_adv = c["d_succ_total_cbf_minus_base"]["bonf_ci"][0] > 0
    cbf_force_adv = (c["d_fti_cbf_minus_base"]["bonf_ci"][1] < 0) and (c["d_rate_cbf_minus_base"]["bonf_ci"][1] < 0)
    gs_force_adv = (c["d_fti_gs_minus_base"]["bonf_ci"][1] < 0) and (c["d_rate_gs_minus_base"]["bonf_ci"][1] < 0)
    cbf_better_fti_than_gs = (c["d_fti_cbf_minus_gs"]["ci95"][1] < 0) and (c["d_rate_cbf_minus_gs"]["ci95"][1] < 0)
    return dict(cbf_succ_adv_base=bool(cbf_succ_adv), cbf_force_adv_base=bool(cbf_force_adv),
                gs_force_adv_base=bool(gs_force_adv), cbf_lower_fti_rate_than_gs=bool(cbf_better_fti_than_gs))


def summarize_system(rows, syskey, base_easy_mask):
    eps = [r[syskey] for r in rows]
    n = len(rows)
    easy_n = int(base_easy_mask.sum())
    easy_ok = sum(bool(e["success"]) for e, em in zip(eps, base_easy_mask) if em)
    return dict(
        n=n, succ_total=round(sum(bool(e["success"]) for e in eps) / n, 4),
        succ_at_60=round(sum(succ_at(e, 60) for e in eps) / n, 4),
        retention_on_baseline_easy_set=(round(easy_ok / easy_n, 4) if easy_n else None),
        fti_mean=round(float(np.mean([float(e["oe_fti"]) for e in eps])), 3),
        force_rate_mean_N=round(float(np.mean([force_rate(e) for e in eps])), 4),
        ms_peak_mean=round(float(np.mean([float(e["oe_ms_peak"]) for e in eps])), 3),
        ms_postK_peak_mean=round(float(np.mean([float(e["oe_ms_postK_peak"]) for e in eps])), 3),
        duration_s_mean=round(float(np.mean([int(e["n_chunks"]) * 0.2 for e in eps])), 3),
    )


def compute_all(rows, meta):
    n = len(rows)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(B, n))

    def arr(syskey, field):
        return np.array([float(r[syskey][field]) for r in rows], dtype=np.float64)

    def rate_arr(syskey):
        return np.array([force_rate(r[syskey]) for r in rows], dtype=np.float64)

    def s60_arr(syskey):
        return np.array([1.0 if succ_at(r[syskey], 60) else 0.0 for r in rows], dtype=np.float64)

    sb, sg, sc = "System-Baseline", "System-GS", "System-CBF"
    comps = dict(
        d_succ_total_cbf_minus_base=ci_dict(arr(sc, "success") - arr(sb, "success"), idx),
        d_succ_at60_cbf_minus_base=ci_dict(s60_arr(sc) - s60_arr(sb), idx),
        d_fti_cbf_minus_base=ci_dict(arr(sc, "oe_fti") - arr(sb, "oe_fti"), idx),
        d_rate_cbf_minus_base=ci_dict(rate_arr(sc) - rate_arr(sb), idx),
        d_ms_total_cbf_minus_base=ci_dict(arr(sc, "oe_ms_peak") - arr(sb, "oe_ms_peak"), idx),
        d_ms_postK_cbf_minus_base=ci_dict(arr(sc, "oe_ms_postK_peak") - arr(sb, "oe_ms_postK_peak"), idx),
        d_succ_total_gs_minus_base=ci_dict(arr(sg, "success") - arr(sb, "success"), idx),
        d_succ_at60_gs_minus_base=ci_dict(s60_arr(sg) - s60_arr(sb), idx),
        d_fti_gs_minus_base=ci_dict(arr(sg, "oe_fti") - arr(sb, "oe_fti"), idx),
        d_rate_gs_minus_base=ci_dict(rate_arr(sg) - rate_arr(sb), idx),
        d_ms_postK_gs_minus_base=ci_dict(arr(sg, "oe_ms_postK_peak") - arr(sb, "oe_ms_postK_peak"), idx),
        # 次要头对头（普通 95% CI 用于分支判定的次级成分，已预注册写明）
        d_succ_total_cbf_minus_gs=ci_dict(arr(sc, "success") - arr(sg, "success"), idx),
        d_fti_cbf_minus_gs=ci_dict(arr(sc, "oe_fti") - arr(sg, "oe_fti"), idx),
        d_rate_cbf_minus_gs=ci_dict(rate_arr(sc) - rate_arr(sg), idx),
    )

    base_easy = np.array([bool(r["base_success"]) for r in rows])
    systems = {sk: summarize_system(rows, sk, base_easy) for sk in ARMS}

    # 门控描述（以 System-Baseline 失败定义 hard）
    flag = np.array([bool(r["gs_flagged"]) for r in rows])
    hard = ~base_easy
    gate_desc = dict(
        n_flagged=int(flag.sum()), n_flag_hard=int((flag & hard).sum()), n_flag_easy=int((flag & base_easy).sum()),
        hard_recall_flagged=round(float((flag & hard).sum() / int(hard.sum())), 4) if hard.sum() else None,
        easy_fpr_flagged=round(float((flag & base_easy).sum() / int(base_easy.sum())), 4) if base_easy.sum() else None,
        gs_unflagged_bitwise_mismatch_count=int(sum(1 for r in rows if not r["gs_flagged"] and r["unflagged_bitwise_equal"] is not True)),
        max_preK_z_diff=round(max(float(r["preK_max_z_diff"]) for r in rows), 12),
    )

    # Gemini 建议的条件转移表：按 GS 是否标记 × baseline 成败分层，看 CBF 在同一批种子上的结局
    trans = {}
    for fflag in [False, True]:
        for bok in [False, True]:
            sub = [r for r in rows if bool(r["gs_flagged"]) == fflag and bool(r["base_success"]) == bok]
            label = f"gs_flag={fflag}_base_succ={bok}"
            ns = len(sub)
            trans[label] = dict(
                n=ns, gs_succ=sum(int(r["gs_success"]) for r in sub), cbf_succ=sum(int(r["cbf_success"]) for r in sub),
                gs_rate=round(sum(r["gs_success"] for r in sub) / ns, 4) if ns else None,
                cbf_rate=round(sum(r["cbf_success"] for r in sub) / ns, 4) if ns else None,
                mean_cbf_minus_gs_succ=round(sum(r["cbf_success"] - r["gs_success"] for r in sub) / ns, 4) if ns else None,
            )

    # 按 5 底座簇分层（每簇 50 局，仅作描述性簇间分布）
    per_ps = {}
    for ps in POLICY_SEEDS:
        sub = [r for r in rows if r["policy_seed"] == ps]
        per_ps[str(ps)] = {sk: round(sum(int(r[sk]["success"]) for r in sub) / len(sub), 4) for sk in ARMS}

    br_in = build_branch_inputs(comps, None, None)
    branch = classify_branch(**br_in)
    return comps, systems, gate_desc, trans, per_ps, br_in, branch


def main():
    if "--self-test" in sys.argv:
        idx = np.random.default_rng(0).integers(0, 20, size=(100, 20))
        c = ci_dict(np.full(20, -1.5), idx)
        assert c["pt"] == -1.5 and c["bonf_ci"] == [-1.5, -1.5]
        assert classify_branch(True, True, True, True).startswith("branchB")
        assert classify_branch(True, False, True, False).startswith("branchA")
        assert classify_branch(False, False, True, False).startswith("branchC")
        assert classify_branch(False, False, False, False).startswith("mixed")
        print("CBF ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(f"{HERE}/cbf_compare_episodes.jsonl")]
    meta = json.load(open(f"{HERE}/cbf_compare_meta.json"))
    assert len(rows) == N_EPISODES, f"rows {len(rows)} != {N_EPISODES}"
    seeds = sorted(r["ep_seed"] for r in rows)
    assert seeds == list(range(SEED0, SEED0 + N_EPISODES)) and all(r["block"] == BLOCK_NAME for r in rows)
    prereg_mtime_now = os.path.getmtime(os.path.join(HERE, "PREREG_CBF_P15.md"))
    prereg_unmodified = abs(prereg_mtime_now - float(meta["prereg_mtime_epoch"])) < 1e-3
    assert prereg_unmodified, "PREREG file modified after formal launch!"

    comps, systems, gate_desc, trans, per_ps, br_in, branch = compute_all(rows, meta)
    ckpt16 = {k: v[:16] for k, v in meta["ckpt_sha256_full"].items()}
    analysis = dict(
        created=time.strftime("%F %T"),
        # 七个强制元字段（Gemini 审查规范）
        study_type="confirmatory_pre_registered_system_boundary_comparison",
        seed_segment=f"{SEED0}-{SEED0+N_EPISODES-1} (offset_dx=+0.01, n=250, 50/ps)",
        dev_exposure_count="0 new dev simulations (79500-79599 untouched by this study)",
        determinism_mode="same_proc_cublas_locked",
        code_and_ckpt_sha256_16=dict(script=meta["script_sha256_16"], core=meta["core_sha256_16"],
                                    analyze=sha16(os.path.abspath(__file__)), gate_clf=meta["gate_clf_sha256_16"],
                                    ckpts=ckpt16),
        metric_scope=dict(primary="succ_total (100 chunk latch), d_fti (pair diff), d_rate (oe_fti/duration N)",
                          windows="succ@60: first_succ_chunk<=60 (0-indexed); oe_ms_postK_peak: ci>=K=20",
                          bonf="primary family M=3 Bonferroni alpha=0.05/3 -> 98.333% CI [0.833%,99.167%]; head-to-head CBF-GS secondary uses ordinary 95% CI for branch ingredient",
                          cfrc_ext_vs_oe_disclosure="CBFRewardWrapper 训练惩罚读取夹爪 3 刚体(gripper0_eef/rightfinger/leftfinger)的 cfrc_ext 平动分量绝对值累加模长>400N 触发 -0.001*(F-400)^2；评测真值 oe_* 为 corrected EnvForceExtractor 的 obj×(peg∪env) 接触力 bulk 提取，口径不同"),
        falsification_rule=dict(branch_inputs=br_in, branch_assigned=branch, wording=BRANCH_WORDING[branch],
                                all_branches_pre_specified=BRANCH_WORDING),
        prereg_mtime_epoch=meta["prereg_mtime_epoch"], formal_meta_created_ts=meta["created_ts"],
        prereg_unmodified_since_launch=bool(prereg_unmodified),
        prereg_before_formal_data=bool(meta["prereg_mtime_epoch"] < meta["created_ts"]),
        primary_bonf_ci_pct=[round(LO_Q, 3), round(HI_Q, 3)], B=B, boot_seed=BOOT_SEED,
        systems=systems, comparisons=comps, gate_descriptive=gate_desc,
        transition_by_gs_flag_and_base_outcome=trans, per_policy_seed_succ_descriptive=per_ps,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    ref10_path = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_system_compare/cbf_compare_analysis.json"
    ref10 = json.load(open(ref10_path))
    cross_off = dict(
        note="跨偏移描述性汇总：+10mm（761600-761849）与 +15mm（762000-762249）使用不同独立新段，仅比较各系统水平点估与偏移变化方向，不作跨段配对 CI",
        ref_plus10_analysis_sha16=sha16(ref10_path), branch_plus10=ref10["falsification_rule"]["branch_assigned"],
        branch_plus15=branch,
        systems_plus10_vs_plus15={sk: dict(
            succ_plus10=ref10["systems"][sk]["succ_total"], succ_plus15=systems[sk]["succ_total"],
            easy_ret_plus10=ref10["systems"][sk]["retention_on_baseline_easy_set"],
            easy_ret_plus15=systems[sk]["retention_on_baseline_easy_set"],
            fti_plus10=ref10["systems"][sk]["fti_mean"], fti_plus15=systems[sk]["fti_mean"],
            rate_plus10=ref10["systems"][sk]["force_rate_mean_N"], rate_plus15=systems[sk]["force_rate_mean_N"],
        ) for sk in ARMS},
    )
    analysis["cross_offset_descriptive_plus10_vs_plus15"] = cross_off
    with open(f"{HERE}/cbf_compare_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    md = [f"# CBF（力惩罚微调）vs 零重训 GateSearch vs Baseline 三系统对照正式报告（{analysis['created']}）", "",
          "## 0. 预注册与审计元数据", "",
          f"- `study_type`：`{analysis['study_type']}`",
          f"- PREREG 冻结先于正式数据：`{analysis['prereg_before_formal_data']}`；启动后 PREREG 未改动：`{analysis['prereg_unmodified_since_launch']}`",
          f"- `seed_segment`：`{analysis['seed_segment']}`（每 ps 50 局）",
          f"- `dev_exposure_count`：`{analysis['dev_exposure_count']}`",
          f"- `determinism_mode`：`{analysis['determinism_mode']}`（`CUBLAS_WORKSPACE_CONFIG={meta['cublas_workspace_config']}`）",
          f"- 未标记 `System-GS` vs `System-Baseline` 逐位恒等违例数：**{gate_desc['gs_unflagged_bitwise_mismatch_count']}**，pre-K 最大 `z` 差：**{gate_desc['max_preK_z_diff']}**",
          f"- 代码与分类器 sha256 前16：`{analysis['code_and_ckpt_sha256_16']['script']}` / `{analysis['code_and_ckpt_sha256_16']['core']}` / `{analysis['code_and_ckpt_sha256_16']['analyze']}` / clf `{analysis['code_and_ckpt_sha256_16']['gate_clf']}`；10 个权重 sha256 前16 见 `cbf_compare_analysis.json`。",
          f"- 口径披露：{analysis['metric_scope']['cfrc_ext_vs_oe_disclosure']}", "",
          "## 1. 三系统核心表现（n=250 同种子配对）", "",
          "| 系统 | succ_total | succ@60 | 在 baseline easy 集合保留率 | FTI 均值 | 单位力率 (N) | ms_peak 均值 | post-K ms 均值 | 平均时长(s) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for sk in ARMS:
        s = systems[sk]
        md.append(f"| `{sk}` | {s['succ_total']:.4f} | {s['succ_at_60']:.4f} | {s['retention_on_baseline_easy_set']} | "
                  f"{s['fti_mean']:.2f} | {s['force_rate_mean_N']:.3f} | {s['ms_peak_mean']:.2f} | {s['ms_postK_peak_mean']:.2f} | {s['duration_s_mean']:.2f} |")
    md += ["", "## 2. 配对差与 98.333% Bonferroni CI（主族 M=3；附带普通 95% CI）", ""]
    for k, v in comps.items():
        ci_type = "Bonf98.333%" if ("_gs" not in k or k.endswith("minus_base")) else "95%"
        main_ci = v["bonf_ci"] if ci_type.startswith("Bonf") else v["ci95"]
        md.append(f"- `{k}`：点差 **{v['pt']:.4f}**，主报 CI `{ci_type}` = **[{main_ci[0]:.4f}, {main_ci[1]:.4f}]**（Bonf CI `{v['bonf_ci']}`，普通 95% CI `{v['ci95']}`）")
    md += ["", f"## 3. 预注册双向分支裁决：`{branch}`", "", f"> {BRANCH_WORDING[branch]}", "",
           f"分支判定输入布尔量：`{json.dumps(br_in, ensure_ascii=False)}`", "",
           "## 4. 按 GateSearch 标记状态与 Baseline 成败分层的 CBF 条件转移表", "",
           "| 分层 | n | GS 成功 | CBF 成功 | CBF - GS 成功差 |", "|---|---|---|---|---|"]
    for label, t in trans.items():
        md.append(f"| `{label}` | {t['n']} | {t['gs_succ']} | {t['cbf_succ']} | {t['mean_cbf_minus_gs_succ']} |")
    md += ["", f"门控描述：{json.dumps(gate_desc, ensure_ascii=False)}", "",
           "## 5. 预注册的跨偏移描述综合（+10mm 冻结结果 vs 本实验 +15mm，独立段不作配对 CI）", "",
           "| 系统 | succ(+10 → +15) | baseline easy 保留(+10 → +15) | FTI 均值(+10 → +15) | 力率均值(+10 → +15) |", "|---|---|---|---|---|"]
    for sk in ARMS:
        co = cross_off["systems_plus10_vs_plus15"][sk]
        md.append(f"| `{sk}` | {co['succ_plus10']:.3f} → {co['succ_plus15']:.3f} | {co['easy_ret_plus10']:.3f} → {co['easy_ret_plus15']:.3f} | {co['fti_plus10']:.2f} → {co['fti_plus15']:.2f} | {co['rate_plus10']:.3f} → {co['rate_plus15']:.3f} |")
    md += ["", f"+10mm 分支：`{cross_off['branch_plus10']}`；+15mm 分支：`{cross_off['branch_plus15']}`。",
           "封箱段 `81000–81199` 全程未触碰。本实验不改变 Stage 1b 在线潜搜索止损裁决。"]
    open(f"{HERE}/CBF_COMPARE_REPORT.md", "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(branch=branch, inputs=br_in, succ={k: v["succ_total"] for k, v in systems.items()}), indent=2, ensure_ascii=False), flush=True)
    print("CBF_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()

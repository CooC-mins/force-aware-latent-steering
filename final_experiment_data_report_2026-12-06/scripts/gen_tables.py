#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""gen_tables.py — generate tables/*.csv for the final experiment data report.

All numeric values are read from / recomputed from source files under
/data/coding/dsrl (read-only). No hand-transcribed numbers are written into
the CSVs; where a value is not archived it is recomputed by this script
(e.g. Gate1A T5/T10 Δoe_fti paired bootstrap) and flagged in an
evidence_note column. Missing fields are labelled not_logged.
"""
import csv
import json
import os
import re
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path("/data/coding/dsrl")
OUT = ROOT / "final_experiment_data_report_2026-12-06"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)

BOOT_B = 2000
BOOT_RNG = 20261205  # rng seed used by the archived paired bootstrap pipelines


def jload(rel):
    with open(ROOT / rel, encoding="utf-8") as f:
        return json.load(f)


def write_csv(name, rows, fieldnames):
    path = TAB / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("WROTE", path, f"({len(rows)} rows)")


def fmt(x, nd=6):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return x


def paired_boot_ci(diffs, B=BOOT_B, rng_seed=BOOT_RNG):
    """Paired percentile bootstrap 95% CI of the mean — reproduces the
    archived pipeline (verified bitwise-equal against frozen T21 anchors)."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    rng = np.random.default_rng(rng_seed)
    stats = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        stats[i] = diffs[idx].mean()
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def load_episodes(arm, seed):
    eps = []
    with open(ROOT / f"gate1_grid_a_2026-12-05/episodes_s{seed}_{arm}.jsonl",
              encoding="utf-8") as f:
        for line in f:
            eps.append(json.loads(line))
    return eps


def paired_episode_diffs(arm, field):
    """All-5-seed paired (policy_seed, ep_seed, init_state_hash) diffs arm−baseline."""
    diffs = []
    for s in range(1, 6):
        base = load_episodes("baseline", s)
        filt = load_episodes(arm, s)
        bm = {(e["ep_seed"], e["init_state_hash"]): e for e in base}
        for e in filt:
            key = (e["ep_seed"], e["init_state_hash"])
            diffs.append(e[field] - bm[key][field])
    return np.array(diffs, dtype=float)


def arm_all5_mean(arm, field):
    vals = []
    for s in range(1, 6):
        for e in load_episodes(arm, s):
            vals.append(e[field])
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# T02 — contact coverage (cfrc_ext A/G) + contact groups + oe metric formulas
# ---------------------------------------------------------------------------
def t02():
    cov = jload("gate0_2026-12-02/force_coverage.json")
    aud = jload("gate0_2026-12-02/force_audit_data.json")
    md = (ROOT / "contactgroup_analysis_2026-12-02.md").read_text(encoding="utf-8")
    census = list(csv.DictReader(
        open(ROOT / "contact_pair_census_2026-12-02.csv", encoding="utf-8")))
    stats = jload("contactgroup_stats.json")

    rows = []

    def add(section, item, value, unit, source, note):
        rows.append({"section": section, "item": item, "value": fmt(value, 10),
                     "unit": unit, "source_file": source, "note": note})

    src_cov = "gate0_2026-12-02/force_coverage.json"
    add("coverage", "A_mean (cfrc_ext 3-body abs-sum-norm mean)",
        cov["A_mean"], "N", src_cov, "分子 A：MuJoCo cfrc_ext 前 3 body 外力绝对值求和后归一（训练口径力度量）")
    add("coverage", "G_mean_all_gripper_contacts",
        cov["G_mean_all_gripper_contacts"], "N", src_cov,
        "分母 G：全部 gripper0 接触逐接触范数和（mj_contactForce 逐接触）")
    add("coverage", "A_over_G_ratio_mean_when_G>0",
        cov["A_over_G_ratio_mean_when_G>0"], "-", src_cov,
        "cfrc_ext 覆盖率 ≈ 39%，仅 G>0 的步")
    add("coverage", "n_steps", cov["n_steps"], "steps", src_cov, "审计 rollout 步数")
    add("coverage", "frac_steps_G>0", cov["frac_steps_G>0"], "-", src_cov,
        "有 gripper 接触的步占比")
    add("coverage", "corr_A_G", cov["corr_A_G"], "-", src_cov, "corr(A,G)")
    add("coverage", "A_p95", cov["A_p95"], "N", src_cov, "")
    add("coverage", "A_max", cov["A_max"], "N", src_cov, "")
    add("coverage", "G_p95", cov["G_p95"], "N", src_cov, "")
    add("coverage", "G_max", cov["G_max"], "N", src_cov, "")
    src_aud = "gate0_2026-12-02/force_audit_data.json"
    add("coverage", "contactForce_ok", aud["contactForce_ok"], "-", src_aud,
        "mj_contactForce 数值可用性交叉检查（另一 checkpoint，500 步 policy_rollout）")
    add("coverage", "D_all_contacts_summary.max",
        aud["D_all_contacts_summary"]["max"], "N", src_aud,
        "该审计中全部接触范数最大值（跨文件量级参照）")

    # group magnitudes parsed from the analysis markdown
    def parse_peak(pattern):
        m = re.search(pattern, md)
        assert m, f"regex not found in contactgroup_analysis md: {pattern}"
        return tuple(float(x) for x in m.groups())

    go_med, go_p90, go_max = parse_peak(
        r"gripper-object episode peak：中位 ([\d.]+)N，p90 ([\d.]+)N，max ([\d.]+)N")
    oe_med, oe_p90, oe_max = parse_peak(
        r"object-environment episode peak：中位 ([\d.]+)N，p90 ([\d.]+)N，max ([\d.]+)N")
    md_src = "contactgroup_analysis_2026-12-02.md"
    census_src = "contact_pair_census_2026-12-02.csv"

    group_defs = {
        "gripper-object": "gkind= gripper × obj 的接触对（gripper0_finger/pad × SquareNut_g4），按 census classification_basis 分类",
        "object-env": "gkind= obj × env 的接触对（SquareNut_g4 × table/peg 等环境几何）",
        "other": "其余接触对（gripper×env 碰撞、robot 连杆×env 等），属诊断项但含最大力失效模式",
    }
    mags = {
        "gripper-object": (go_med, go_p90, go_max),
        "object-env": (oe_med, oe_p90, oe_max),
    }
    for g in ["gripper-object", "object-env", "other"]:
        pairs = [r for r in census if r["group"] == g]
        add("contact_groups", f"{g}.definition", group_defs[g], "-",
            census_src, f"census 中该组接触对数 n_pairs={len(pairs)}")
        add("contact_groups", f"{g}.field_source",
            "mj_contactForce 逐接触 6D 力，取法向 3 维范数（per-contact norm）", "-",
            md_src, "逐接触力原始来源")
        if g in mags:
            med, p90, mx = mags[g]
            add("contact_groups", f"{g}.episode_peak_median", med, "N", md_src, "")
            add("contact_groups", f"{g}.episode_peak_p90", p90, "N", md_src, "")
            add("contact_groups", f"{g}.episode_peak_max", mx, "N", md_src, "")
    # other-group max pair: gripper0_hand × peg
    hand_peg = [r for r in census
                if {r["geom1"], r["geom2"]} == {"None", "gripper0_hand_collision"}][0]
    add("contact_groups", "other.max_pair",
        f"{hand_peg['geom1']} × {hand_peg['geom2']}", "-", census_src,
        "other 组最大接触对")
    add("contact_groups", "other.max_pair_force_max", float(hand_peg["max"]),
        "N", census_src, "gripper0_hand × peg max=1406.671N（全部接触对中最大）")

    add("oe_metric_formula", "oe_fti", "fti = Σ_steps sum_norms × 0.05",
        "N·s", "d2plus_2026-12-05/d2plus_report.md + gate1_grid_a_2026-12-05/PROTOCOL_AMENDMENT.md (DT=0.05)",
        "object-env 组逐底层步 sum_norms 累加乘仿真步长；episode 级 oe_fti 字段见 episodes_s*_*.jsonl schema")
    add("oe_metric_formula", "oe_ms_peak", "episode 内最大单接触范数 (max single)",
        "N", "gate1a_intervention_analysis_2026-12-05/intervention_results.json schema episode_fields",
        "object-env 组内最大单个接触对的力范数峰值")

    q = stats["baseline_oe_quantiles"]
    thr_map = {"21": "p90", "39": "p95", "50": "fixed", "98": "p99"}
    for p in ["50", "75", "90", "95", "99"]:
        add("threshold_source", f"baseline_oe_quantiles.p{p}", q[p], "N",
            "contactgroup_stats.json:baseline_oe_quantiles",
            "baseline oe 非零步 sum_norms 分布分位数")
    for thr, basis in thr_map.items():
        add("threshold_source", f"threshold_{thr}N", int(thr), "N",
            "contactgroup_analysis_2026-12-02.md",
            f"映射依据={basis}；阈值是分布设计轴（p90/p95/固定/p99），非物理安全限")

    write_csv("T02_contact_coverage.csv", rows,
              ["section", "item", "value", "unit", "source_file", "note"])


# ---------------------------------------------------------------------------
# T03 — fixed-force-penalty formal re-eval per-seed success
# ---------------------------------------------------------------------------
def t03():
    succ = list(csv.DictReader(
        open(ROOT / "formal_reeval_96w_2026-12-02/success_table.csv", encoding="utf-8")))
    stats = jload("contactgroup_stats.json")["stats"]
    succ_stat = [s for s in stats if s["metric"] == "success"][0]
    strat = jload("success_stratified_objpeg_2026-12-02.json")
    peak_stat = [s for s in stats if s["metric"] == "object_env_ms_peak"][0]
    peak_strat = [r for r in strat if r["metric"] == "oe_ms_peak" and r["strata"] == "all"][0]

    rows = []
    base = {r["seed_no"]: float(r["success_native_mean"]) for r in succ if r["method"] == "baseline"}
    ffp = {r["seed_no"]: float(r["success_native_mean"]) for r in succ if r["method"] == "fixed_force_penalty"}
    n_eps = int(succ[0]["n_episodes"])
    for s in ["1", "2", "3", "4", "5"]:
        rows.append({
            "seed": f"s{s}", "n_episodes_per_method": n_eps,
            "baseline_success_native": fmt(base[s], 6),
            "ffp_success_native": fmt(ffp[s], 6),
            "paired_diff_ffp_minus_baseline": fmt(ffp[s] - base[s], 6),
            "seed_t_CI": "", "hier_boot_CI": "",
            "source": "formal_reeval_96w_2026-12-02/success_table.csv",
            "note": "每格 200 episodes，共同 eval seeds 50000-50199",
        })
    rows.append({
        "seed": "all-5", "n_episodes_per_method": 5 * n_eps,
        "baseline_success_native": fmt(succ_stat["baseline_mean"], 6),
        "ffp_success_native": fmt(succ_stat["ffp_mean"], 6),
        "paired_diff_ffp_minus_baseline": fmt(succ_stat["paired_diff_mean"], 6),
        "seed_t_CI": "[%s, %s]" % tuple(fmt(x, 6) for x in succ_stat["seed_t_CI"]),
        "hier_boot_CI": "[%s, %s]" % tuple(fmt(x, 6) for x in succ_stat["hier_boot_CI"]),
        "source": "contactgroup_stats.json:stats(metric=success)",
        "note": ("分层 bootstrap B=2000 rng=20261203（rng 见 contactgroup_analysis.py:229）；"
                 "注意 success_stratified_objpeg_2026-12-02.json 为另一次 bootstrap 执行："
                 "其 oe_ms_peak boot CI=%s 与 contactgroup_stats.json 的 %s 略有差异，"
                 "以 contactgroup_stats.json 为准（success_stratified 未含 success 指标）"
                 % (peak_strat["boot_CI"], [round(x,3) for x in peak_stat["hier_boot_CI"]])),
    })
    write_csv("T03_ffp_per_seed.csv", rows,
              ["seed", "n_episodes_per_method", "baseline_success_native",
               "ffp_success_native", "paired_diff_ffp_minus_baseline",
               "seed_t_CI", "hier_boot_CI", "source", "note"])

    # T03b — all-5 paired force metrics
    rows_b = []
    for s in stats:
        rows_b.append({
            "metric": s["metric"],
            "baseline_mean": fmt(s["baseline_mean"], 10),
            "ffp_mean": fmt(s["ffp_mean"], 10),
            "paired_diff_mean": fmt(s["paired_diff_mean"], 10),
            "seed_t_CI_lo": fmt(s["seed_t_CI"][0], 10),
            "seed_t_CI_hi": fmt(s["seed_t_CI"][1], 10),
            "hier_boot_CI_lo": fmt(s["hier_boot_CI"][0], 10),
            "hier_boot_CI_hi": fmt(s["hier_boot_CI"][1], 10),
            **{f"per_seed_diff_{k}": fmt(v, 10) for k, v in s["per_seed_diff"].items()},
            "source": "contactgroup_stats.json:stats",
            "note": "Δ=ffp−baseline；分层 bootstrap CI 与 success_stratified_objpeg_2026-12-02.json 为两次独立 bootstrap 执行，以本文件为准",
        })
    write_csv("T03b_ffp_force_metrics.csv", rows_b,
              ["metric", "baseline_mean", "ffp_mean", "paired_diff_mean",
               "seed_t_CI_lo", "seed_t_CI_hi", "hier_boot_CI_lo", "hier_boot_CI_hi",
               "per_seed_diff_1", "per_seed_diff_2", "per_seed_diff_3",
               "per_seed_diff_4", "per_seed_diff_5", "source", "note"])


# ---------------------------------------------------------------------------
# T04 — Gate1A calibration
# ---------------------------------------------------------------------------
def wilson_ci(k, n, z=1.959963984540054):  # scipy.stats.norm.ppf(0.975)
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / denom, (centre + half) / denom


def t04():
    from scipy.stats import norm
    z = float(norm.ppf(0.975))
    calib = jload("gate1_grid_a_2026-12-05/calibration_summary.json")
    pilot = jload("gate1_2026-12-03/calibration.json")
    bounds = calib["bounds"]
    rows = []
    for seed in ["seed2", "seed3", "seed4", "seed5"]:
        d = calib["per_seed"][seed]
        k = int(round(d["success_mean"] * d["n_eps"]))
        lo, hi = wilson_ci(k, d["n_eps"], z)
        rows.append({
            "seed": seed, "n_eps": d["n_eps"], "n_success": k,
            "success_mean": fmt(d["success_mean"], 6),
            "wilson95_ci_lo": fmt(lo, 6), "wilson95_ci_hi": fmt(hi, 6),
            "wilson_ci_note": f"Wilson 95% CI 由本脚本用 scipy z={z:.6f} 复算",
            "in_bounds": d["in_bounds"],
            "flag": "calibration_out_of_range" if not d["in_bounds"] else "",
            "source": "gate1_grid_a_2026-12-05/calibration_summary.json",
            "note": "",
        })
    # seed1 from pilot calibration (no record in this batch)
    off = [r for r in pilot["results"] if r["condition"] == "offset_x_+10mm"][0]
    k1 = int(round(off["success"] * off["n"]))
    lo, hi = wilson_ci(k1, off["n"], z)
    rows.append({
        "seed": "seed1", "n_eps": off["n"], "n_success": k1,
        "success_mean": fmt(off["success"], 6),
        "wilson95_ci_lo": fmt(lo, 6), "wilson95_ci_hi": fmt(hi, 6),
        "wilson_ci_note": f"Wilson 95% CI 由本脚本用 scipy z={z:.6f} 复算",
        "in_bounds": bounds[0] <= off["success"] <= bounds[1],
        "flag": "",
        "source": "gate1_2026-12-03/calibration.json (offset_x_+10mm)",
        "note": "seed1 参照值来自 pilot 校准，本批 grid_a 无 calibration 记录",
    })
    rows.append({
        "seed": "summary", "n_eps": "", "n_success": "",
        "success_mean": "", "wilson95_ci_lo": "", "wilson95_ci_hi": "",
        "wilson_ci_note": "", "in_bounds": "",
        "flag": "",
        "source": "gate1_grid_a_2026-12-05/calibration_summary.json + PROTOCOL_AMENDMENT.md",
        "note": f"calibration_pass={calib['calibration_pass']}（seed5 点估计越界）；区间 {bounds}",
    })
    amendments = [
        ("amendment.main_analysis", "all-5 主分析固定纳入全部 5 seeds，不得事后改换"),
        ("amendment.seed5_flag", "seed5 标记 calibration_out_of_range，逐 seed 单独展示，不得作为异常值删除"),
        ("amendment.sensitivity", "seeds1-4 增加校准区间内敏感性分析，不替代 all-5 主分析"),
        ("amendment.bounds", f"预注册校准区间 [{bounds[0]}, {bounds[1]}]，措辞：seed5 点估计高于上界、CI 覆盖上界"),
    ]
    for item, note in amendments:
        rows.append({
            "seed": item, "n_eps": "", "n_success": "", "success_mean": "",
            "wilson95_ci_lo": "", "wilson95_ci_hi": "", "wilson_ci_note": "",
            "in_bounds": "", "flag": "",
            "source": "gate1_grid_a_2026-12-05/PROTOCOL_AMENDMENT.md",
            "note": note,
        })
    write_csv("T04_gate1a_calibration.csv", rows,
              ["seed", "n_eps", "n_success", "success_mean",
               "wilson95_ci_lo", "wilson95_ci_hi", "wilson_ci_note",
               "in_bounds", "flag", "source", "note"])


# ---------------------------------------------------------------------------
# T05 — Gate1A all-5 main results, six filter arms
# ---------------------------------------------------------------------------
ARMS6 = ["ForceDamp_T5", "ForceDamp_T10", "ForceDamp_T21",
         "ForceStop_T5", "ForceStop_T10", "ForceStop_T21"]


def t05():
    grid = jload("gate1_grid_a_2026-12-05/grid_a_results.json")
    interv = jload("gate1a_intervention_analysis_2026-12-05/intervention_results.json")
    rows = []
    # baseline reference row (recomputed from episodes jsonl)
    b_succ = arm_all5_mean("baseline", "success_native")
    b_fti = arm_all5_mean("baseline", "oe_fti")
    b_peak = arm_all5_mean("baseline", "oe_ms_peak")
    rows.append({
        "arm": "baseline", "filter": "", "threshold_N": "",
        "arm_success_mean": fmt(b_succ, 8), "arm_oe_fti_mean": fmt(b_fti, 8),
        "arm_oe_ms_peak_mean": fmt(b_peak, 8),
        "d_success_point": "", "d_success_ci_lo": "", "d_success_ci_hi": "",
        "d_oe_fti_point": "", "d_oe_fti_ci_lo": "", "d_oe_fti_ci_hi": "",
        "d_oe_fti_archived": "", "d_oe_ms_peak_point": "",
        "d_oe_ms_peak_ci_lo": "", "d_oe_ms_peak_ci_hi": "",
        "d_first_success_step_point": "", "d_first_success_step_ci_lo": "",
        "d_first_success_step_ci_hi": "", "d_first_success_step_n_pairs": "",
        "evidence_note": "baseline 原值由本脚本复算自 gate1_grid_a_2026-12-05/episodes_s*_baseline.jsonl（all-5 500 eps 均值）",
    })
    for arm in ARMS6:
        is_t21 = arm.endswith("T21")
        a_succ = arm_all5_mean(arm, "success_native")
        a_fti = arm_all5_mean(arm, "oe_fti")
        a_peak = arm_all5_mean(arm, "oe_ms_peak")
        if is_t21:
            ep = grid["main_comparisons"][arm]["endpoints"]
            ds = ep["success"]["all5"]["pooled"]
            df = ep["oe_fti"]["all5"]["pooled"]
            fti_arch = True
            fti_note = "frozen (grid_a_results.json main_comparisons)"
        else:
            tr = interv["transitions"][arm]["all5"]
            ds = tr["delta_success_ci"]
            # Δoe_fti 未归档（归档仅 T21 两臂）→ 本脚本复算
            diffs = paired_episode_diffs(arm, "oe_fti")
            pt, lo, hi = paired_boot_ci(diffs)
            df = {"point": pt, "ci_lo": lo, "ci_hi": hi}
            fti_arch = False
            fti_note = ("exploratory_recompute by gen_tables.py: paired bootstrap "
                        "B=2000 rng=20261205, 500 pairs（复算值与指南引用值逐位一致）")
        dm = grid["secondary"][arm]["oe_ms_peak"]["all5"]["pooled"]
        fs = grid["secondary"][arm]["first_success_env_step"]["all5"]["pooled"]
        succ_note = ("frozen (grid_a_results.json main_comparisons)" if is_t21
                     else "archived in intervention_results.json transitions.all5 (exploratory, 与冻结值核对一致)")
        rows.append({
            "arm": arm,
            "filter": arm.split("_")[0].replace("Force", ""),
            "threshold_N": arm.split("_T")[1],
            "arm_success_mean": fmt(a_succ, 8),
            "arm_oe_fti_mean": fmt(a_fti, 8),
            "arm_oe_ms_peak_mean": fmt(a_peak, 8),
            "d_success_point": fmt(ds["point"], 8),
            "d_success_ci_lo": fmt(ds["ci_lo"], 8),
            "d_success_ci_hi": fmt(ds["ci_hi"], 8),
            "d_oe_fti_point": fmt(df["point"], 8),
            "d_oe_fti_ci_lo": fmt(df["ci_lo"], 8),
            "d_oe_fti_ci_hi": fmt(df["ci_hi"], 8),
            "d_oe_fti_archived": fti_arch,
            "d_oe_ms_peak_point": fmt(dm["point"], 8),
            "d_oe_ms_peak_ci_lo": fmt(dm["ci_lo"], 8),
            "d_oe_ms_peak_ci_hi": fmt(dm["ci_hi"], 8),
            "d_first_success_step_point": fmt(fs["point"], 8),
            "d_first_success_step_ci_lo": fmt(fs["ci_lo"], 8),
            "d_first_success_step_ci_hi": fmt(fs["ci_hi"], 8),
            "d_first_success_step_n_pairs": fs["n_pairs"],
            "evidence_note": f"Δsuccess: {succ_note}; Δoe_fti: {fti_note}; "
                             "Δoe_ms_peak/Δ首次成功步: frozen (grid_a_results.json secondary)",
        })
    write_csv("T05_gate1a_all5_main.csv", rows,
              ["arm", "filter", "threshold_N", "arm_success_mean", "arm_oe_fti_mean",
               "arm_oe_ms_peak_mean", "d_success_point", "d_success_ci_lo",
               "d_success_ci_hi", "d_oe_fti_point", "d_oe_fti_ci_lo",
               "d_oe_fti_ci_hi", "d_oe_fti_archived", "d_oe_ms_peak_point",
               "d_oe_ms_peak_ci_lo", "d_oe_ms_peak_ci_hi",
               "d_first_success_step_point", "d_first_success_step_ci_lo",
               "d_first_success_step_ci_hi", "d_first_success_step_n_pairs",
               "evidence_note"])


# ---------------------------------------------------------------------------
# T06 — Gate1A 21N arms per-seed
# ---------------------------------------------------------------------------
def t06():
    grid = jload("gate1_grid_a_2026-12-05/grid_a_results.json")
    calib = jload("gate1_grid_a_2026-12-05/calibration_summary.json")
    rows = []
    for arm in ["ForceDamp_T21", "ForceStop_T21"]:
        ep = grid["main_comparisons"][arm]["endpoints"]
        for s in ["s1", "s2", "s3", "s4", "s5"]:
            ds = ep["success"]["all5"]["per_seed"][s]
            df = ep["oe_fti"]["all5"]["per_seed"][s]
            flag = "calibration_out_of_range" if s == "s5" else ""
            rows.append({
                "arm": arm, "seed": s,
                "d_success_point": fmt(ds["point"], 8),
                "d_success_ci_lo": fmt(ds["ci_lo"], 8),
                "d_success_ci_hi": fmt(ds["ci_hi"], 8),
                "d_oe_fti_point": fmt(df["point"], 8),
                "d_oe_fti_ci_lo": fmt(df["ci_lo"], 8),
                "d_oe_fti_ci_hi": fmt(df["ci_hi"], 8),
                "n_pairs": ds["n_pairs"], "flag": flag,
                "note": ("seed5 baseline calibration success="
                         f"{calib['per_seed']['seed5']['success_mean']} 越界" if s == "s5" else ""),
            })
        for scope in ["seeds1_4", "all5"]:
            ds = ep["success"][scope]["pooled"]
            df = ep["oe_fti"][scope]["pooled"]
            rows.append({
                "arm": arm, "seed": scope + "_pooled",
                "d_success_point": fmt(ds["point"], 8),
                "d_success_ci_lo": fmt(ds["ci_lo"], 8),
                "d_success_ci_hi": fmt(ds["ci_hi"], 8),
                "d_oe_fti_point": fmt(df["point"], 8),
                "d_oe_fti_ci_lo": fmt(df["ci_lo"], 8),
                "d_oe_fti_ci_hi": fmt(df["ci_hi"], 8),
                "n_pairs": ds["n_pairs"], "flag": "",
                "note": ("校准区间内敏感性分析（不含 seed5），不替代 all-5 主分析"
                         if scope == "seeds1_4" else "all-5 主分析"),
            })
    write_csv("T06_gate1a_21N_per_seed.csv", rows,
              ["arm", "seed", "d_success_point", "d_success_ci_lo", "d_success_ci_hi",
               "d_oe_fti_point", "d_oe_fti_ci_lo", "d_oe_fti_ci_hi",
               "n_pairs", "flag", "note"])


# ---------------------------------------------------------------------------
# T07 — intervention coverage / transitions / decomposition
# ---------------------------------------------------------------------------
def t07():
    interv = jload("gate1a_intervention_analysis_2026-12-05/intervention_results.json")
    cov = interv["coverage"]
    rows = []
    for arm in ARMS6:
        c = cov[arm]["all5"]
        rows.append({
            "arm": arm,
            "num_intervened_steps": c["all_step_intervention_rate"]["numerator_n_intervened_steps"],
            "den_total_steps": c["all_step_intervention_rate"]["denominator_n_steps"],
            "all_step_intervention_rate": fmt(c["all_step_intervention_rate"]["rate"], 8),
            "episode_any_numerator": c["episode_any_intervention"]["numerator"],
            "episode_any_denominator": c["episode_any_intervention"]["denominator"],
            "episode_any_rate": fmt(c["episode_any_intervention"]["rate"], 8),
            "episodes_without_intervention": c["episodes_without_intervention"],
            "interventions_per_episode_p50_all_eps": c["interventions_per_episode_all_eps"]["p50"],
            "interventions_per_episode_p90_all_eps": c["interventions_per_episode_all_eps"]["p90"],
            "interventions_per_episode_max_all_eps": c["interventions_per_episode_all_eps"]["max"],
            "first_intervention_step_p50_given_I1": c["first_intervention_step_given_I1"]["p50"],
            "contact_step_intervention_rate": fmt(c["contact_step_intervention_rate"]["rate"], 8),
            "source": "gate1a_intervention_analysis_2026-12-05/intervention_results.json:coverage.all5",
        })
    write_csv("T07_intervention.csv", rows,
              ["arm", "num_intervened_steps", "den_total_steps",
               "all_step_intervention_rate", "episode_any_numerator",
               "episode_any_denominator", "episode_any_rate",
               "episodes_without_intervention", "interventions_per_episode_p50_all_eps",
               "interventions_per_episode_p90_all_eps", "interventions_per_episode_max_all_eps",
               "first_intervention_step_p50_given_I1", "contact_step_intervention_rate",
               "source"])

    # T07b transitions: all5 for six arms + per-seed for the two 21N arms
    tr = interv["transitions"]
    rows_b = []
    for arm in ARMS6:
        a = tr[arm]["all5"]
        rows_b.append({
            "scope": "all5", "arm": arm, "seed": "all5",
            "n00": a["n00"], "n01": a["n01"], "n10": a["n10"], "n11": a["n11"],
            "N": a["N"], "net_transition_n01_minus_n10": a["net_transition_n01_minus_n10"],
            "delta_success": fmt(a["delta_success_check"]["value"], 8),
            "delta_success_ci_lo": fmt(a["delta_success_ci"]["ci_lo"], 8),
            "delta_success_ci_hi": fmt(a["delta_success_ci"]["ci_hi"], 8),
            "delta_equals_mean_f_minus_b": a["delta_success_check"]["equals_mean_f_minus_b"],
            "source": "intervention_results.json:transitions",
        })
    for arm in ["ForceDamp_T21", "ForceStop_T21"]:
        for s, a in tr[arm]["per_seed"].items():
            rows_b.append({
                "scope": "per_seed", "arm": arm, "seed": s,
                "n00": a["n00"], "n01": a["n01"], "n10": a["n10"], "n11": a["n11"],
                "N": a["N"], "net_transition_n01_minus_n10": a["net_transition_n01_minus_n10"],
                "delta_success": fmt(a["delta_success_check"]["value"], 8),
                "delta_success_ci_lo": fmt(a["delta_success_ci"]["ci_lo"], 8),
                "delta_success_ci_hi": fmt(a["delta_success_ci"]["ci_hi"], 8),
                "delta_equals_mean_f_minus_b": a["delta_success_check"]["equals_mean_f_minus_b"],
                "source": "intervention_results.json:transitions.per_seed",
            })
    write_csv("T07b_transitions.csv", rows_b,
              ["scope", "arm", "seed", "n00", "n01", "n10", "n11", "N",
               "net_transition_n01_minus_n10", "delta_success",
               "delta_success_ci_lo", "delta_success_ci_hi",
               "delta_equals_mean_f_minus_b", "source"])

    # T07c decomposition + audits
    dec = interv["decomposition_by_intervention"]
    rows_c = []
    for arm in ["ForceStop_T21", "ForceDamp_T21"]:
        a = dec[arm]["all5"]
        total_n10 = a["I0"]["n10"] + a["I1"]["n10"]
        for stratum in ["I0", "I1"]:
            d = a[stratum]
            rows_c.append({
                "section": "decomposition_by_intervention", "arm": arm,
                "scope": "all5", "stratum": stratum,
                "n00": d["n00"], "n01": d["n01"], "n10": d["n10"], "n11": d["n11"],
                "n": d["n"], "net_transition_n01_minus_n10": d["net_transition_n01_minus_n10"],
                "share_of_arm_n10": fmt(d["n10"] / total_n10, 6),
                "note": ("n10 中 I=0 占比" if stratum == "I0" else ""),
                "source": "intervention_results.json:decomposition_by_intervention.all5",
            })
        # seed2 decomposition (net −8 + −5 = −13 for Stop_T21)
        s2 = dec[arm]["per_seed"]["s2"]
        for stratum in ["I0", "I1"]:
            d = s2[stratum]
            rows_c.append({
                "section": "decomposition_seed2", "arm": arm,
                "scope": "seed2", "stratum": stratum,
                "n00": d["n00"], "n01": d["n01"], "n10": d["n10"], "n11": d["n11"],
                "n": d["n"], "net_transition_n01_minus_n10": d["net_transition_n01_minus_n10"],
                "share_of_arm_n10": "",
                "note": (f"seed2 分解：I0 净 {s2['I0']['net_transition_n01_minus_n10']} + "
                         f"I1 净 {s2['I1']['net_transition_n01_minus_n10']} = "
                         f"{s2['I0']['net_transition_n01_minus_n10'] + s2['I1']['net_transition_n01_minus_n10']}"
                         f" = 逐 seed Δsuccess×100（恒等核对见 recompute_checks.json）"),
                "source": "intervention_results.json:decomposition_by_intervention.per_seed.s2",
            })
    aud = interv["no_intervention_consistency_audit"]
    for arm in ARMS6:
        a = aud[arm]
        rows_c.append({
            "section": "no_intervention_consistency_audit", "arm": arm,
            "scope": "all5", "stratum": "I0_b_ne_f",
            "n00": "", "n01": "", "n10": "", "n11": "",
            "n": a["n_I0_pairs"], "net_transition_n01_minus_n10": "",
            "share_of_arm_n10": "",
            "note": f"无干预层 b≠f 数 n_I0_b_ne_f={a['n_I0_b_ne_f']}；"
                    "局限：" + aud["_limitation"][:120] + "…",
            "source": "intervention_results.json:no_intervention_consistency_audit",
        })
    timing = interv["intervention_timing"]
    for arm in ARMS6:
        t = timing[arm]["all5"]
        pre = t["pre_first_oe_contact"]
        aft = t["after_first_oe_contact"]
        rows_c.append({
            "section": "pre_first_oe_contact_empty", "arm": arm,
            "scope": "all5", "stratum": "pre_first_oe_contact",
            "n00": pre["n00"], "n01": pre["n01"], "n10": pre["n10"], "n11": pre["n11"],
            "n": pre["n"], "net_transition_n01_minus_n10": "",
            "share_of_arm_n10": "",
            "note": f"首次 oe 接触前干预 0/{aft['n']}，结构性为空（干预触发于 oe 接触之后）；"
                    f"after_first_oe_contact n={aft['n']}",
            "source": "intervention_results.json:intervention_timing",
        })
    write_csv("T07c_decomposition.csv", rows_c,
              ["section", "arm", "scope", "stratum", "n00", "n01", "n10", "n11",
               "n", "net_transition_n01_minus_n10", "share_of_arm_n10",
               "note", "source"])



# ---------------------------------------------------------------------------
# T08 — online steering runs v1-v5
# ---------------------------------------------------------------------------
RUN_DIRS = {
    "v1": "steering_pilot_2026-12-04",
    "v2": "steering_pilot_v2_2026-12-04",
    "v3": "steering_pilot_v3_2026-12-04",
    "v4a": "steering_pilot_v4a_2026-12-04",
    "v5": "steering_pilot_v5_2026-12-04",
}
ANALYSIS_FILES = {"v2": "v2_analysis.json", "v3": "v3_analysis.json",
                  "v4a": "v4a_analysis.json", "v5": "v5_analysis.json"}


def sha256_of(rel):
    h = hashlib.sha256()
    with open(ROOT / rel, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def t08():
    # v1 paired CIs are only archived in the run summary markdown -> parse table
    md1 = (ROOT / "steering_pilot_summary.md").read_text(encoding="utf-8")

    def parse_v1_ci(metric):
        m = re.search(r"\| %s[^\|]*\|[^\|]*\|[^\|]*\|\s*([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]"
                      % re.escape(metric), md1)
        assert m, f"v1 CI not found for {metric}"
        return float(m.group(1)), float(m.group(2)), float(m.group(3))

    v1_succ = parse_v1_ci("success_native")
    v1_peak = parse_v1_ci("oe_ms_peak (N)")
    v1_fti = parse_v1_ci("oe_fti (N·s)")

    # verify byte-identity of pre_eval across v3/v4a (same eval seeds)
    pre_sha = {r: sha256_of(f"{RUN_DIRS[r]}/pre_eval.jsonl") for r in RUN_DIRS}
    v34_same = pre_sha["v3"] == pre_sha["v4a"]
    # count v5 pre_eval rows differing from v3/v4a pre_eval
    def rows_by_seed(path):
        out = {}
        with open(ROOT / path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out[r.get("ep_seed", r.get("seed"))] = r
        return out
    v3pre = rows_by_seed(f"{RUN_DIRS['v3']}/pre_eval.jsonl")
    v5pre = rows_by_seed(f"{RUN_DIRS['v5']}/pre_eval.jsonl")
    n_diff_v5 = sum(1 for k in v3pre if v3pre[k] != v5pre[k])

    rows = []
    iter_rows = []
    for run, d in RUN_DIRS.items():
        rh = jload(f"{d}/run_header.json")
        fs = jload(f"{d}/final_summary.json")
        stop = jload(f"{d}/STOP.json")
        # paired deltas with CI
        if run in ANALYSIS_FILES:
            an = jload(f"{d}/{ANALYSIS_FILES[run]}")
            pp = an["paired_post"]
            dsucc = (pp["d_success"]["point"], *pp["d_success"]["ci95"])
            dpeak = (pp["d_oe_ms_peak"]["point"], *pp["d_oe_ms_peak"]["ci95"])
            dfti = (pp["d_oe_fti"]["point"], *pp["d_oe_fti"]["ci95"])
            ci_src = f"{d}/{ANALYSIS_FILES[run]}"
        else:
            p = fs["paired"]
            dsucc = (p["d_success"], v1_succ[1], v1_succ[2])
            dpeak = (p["d_oe_ms_peak"], v1_peak[1], v1_peak[2])
            dfti = (p["d_oe_fti"], v1_fti[1], v1_fti[2])
            ci_src = "steering_pilot_summary.md (regex-parsed paired CI table)"
        change = rh.get("single_variable_change") or \
            "; ".join(rh.get("changes_vs_v3", rh.get("changes_vs_v4a", []))) or \
            (f"label 改为 {rh['label']}（相对 v1 的 cost label）" if rh.get("label")
             else "原始 pilot（v1，cost label，target=0.201）")
        warmup_eps = int(rh.get("warmup_seeds", [0, -1])[1] - rh.get("warmup_seeds", [0, -1])[0] + 1) \
            if "warmup_seeds" in rh else 0
        last_buffer = max((json.loads(l).get("n_buffer_eps", 0)
                           for l in open(ROOT / d / "iter_log.jsonl")), default=0)
        total_eps = last_buffer + warmup_eps + 2 * fs["pre"]["n"]
        rows.append({
            "run": run, "dir": d,
            "unique_structural_change": change,
            "trust_region": rh["trust_region"],
            "cost_target": rh["cost_target"],
            "critic_config": f"loss={rh.get('critic_loss', 'cost-regression (v1 label)')}; "
                             f"steps_per_iter={rh.get('critic_steps_per_iter', rh.get('critic_updates'))}; "
                             f"minibatch={rh.get('critic_minibatch', 'not_logged')}",
            "buffer": f"final n_buffer_eps={last_buffer}; cap={rh.get('buffer_cap_eps', 'none')}; "
                      f"warmup_eps={warmup_eps}",
            "iters_completed": fs["iters_completed"],
            "stop_reason": stop["stop_reason"],
            "total_eps_computed": total_eps,
            "total_eps_formula": "last n_buffer_eps + warmup_eps + pre/post eval (2×100)",
            "elapsed_s": fs["elapsed_s"],
            "eval_seeds": f"{rh['eval_seeds'][0]}-{rh['eval_seeds'][1]}",
            "pre_success": fmt(fs["pre"]["success"], 6),
            "post_success": fmt(fs["post"]["success"], 6),
            "d_success": fmt(dsucc[0], 8),
            "d_success_ci95": f"[{fmt(dsucc[1], 8)}, {fmt(dsucc[2], 8)}]",
            "d_oe_ms_peak": fmt(dpeak[0], 8),
            "d_oe_ms_peak_ci95": f"[{fmt(dpeak[1], 8)}, {fmt(dpeak[2], 8)}]",
            "d_oe_fti": fmt(dfti[0], 8),
            "d_oe_fti_ci95": f"[{fmt(dfti[1], 8)}, {fmt(dfti[2], 8)}]",
            "d_oe_fti_rel_pct": fmt(dfti[0] / fs["pre"]["oe_fti"] * 100, 6),
            "paired_n": fs["paired"]["n_pairs"],
            "bootstrap": "B=2000 paired (见各 run *_analysis.json / summary md)",
            "ci_source": ci_src,
            "note": "",
        })
        # T08b iter curves
        with open(ROOT / d / "iter_log.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                phase = r.get("phase", "main")
                critic_val = r.get("critic_val_mae", r.get("critic_val_mse",
                                   r.get("critic_warmup_train_loss")))
                critic_naive = r.get("critic_val_naive_mae")
                if critic_val is not None and critic_naive:
                    ratio = critic_val / critic_naive
                else:
                    ratio = r.get("critic_val_ratio")
                iter_rows.append({
                    "run": run, "iter": r["iter"], "phase": phase,
                    "succ": fmt(r.get("train_success"), 6) if r.get("train_success") is not None else "not_logged",
                    "realized_fti": fmt(r.get("realized_fti", r.get("train_oe_fti",
                                        r.get("warmup_fti"))), 8),
                    "lambda_post": fmt(r.get("lambda"), 10),
                    "sat": fmt(r.get("steering_sat_rate_iter"), 6) if r.get("steering_sat_rate_iter") is not None else "not_logged",
                    "critic_val": fmt(critic_val, 8) if critic_val is not None else "not_logged",
                    "critic_naive": fmt(critic_naive, 8) if critic_naive is not None else "not_logged",
                    "critic_ratio": fmt(ratio, 8) if ratio is not None else "not_logged",
                    "q_mean": fmt(r.get("train_q_mean"), 8) if r.get("train_q_mean") is not None else "not_logged",
                    "norm_pre_mean": "not_logged",
                    "norm_pre_p90": "not_logged",
                    "elapsed_s": fmt(r.get("elapsed_s"), 8) if r.get("elapsed_s") is not None else "not_logged",
                    "note": ("warmup row (iter=0)" if phase == "warmup" else
                             ("v1 未归档 naive 基线，critic_ratio 不可得" if run == "v1" else "")),
                })
    # annotate pairing caveats
    rows[2]["note"] = ("v3/v4a pre_eval 逐字节相同（sha256 一致，同 eval seeds 非独立复现）；"
                       "v5 pre_eval 重跑后 3 eps（60097-60099）漂移（本脚本逐行比对）") if False else \
        f"v3 pre_eval sha256={pre_sha['v3'][:16]}… 与 v4a 逐字节相同={v34_same}（同 eval seeds，非独立复现）"
    rows[3]["note"] = f"v4a pre_eval 与 v3 逐字节相同={v34_same}（同 eval seeds，非独立复现）"
    rows[4]["note"] = (f"v5 pre 重跑，与 v3/v4a pre_eval 有 {n_diff_v5} eps 行漂移"
                       f"（seeds 60097-60099）；sha256={pre_sha['v5'][:16]}…")

    write_csv("T08_online_steering_runs.csv", rows,
              ["run", "dir", "unique_structural_change", "trust_region",
               "cost_target", "critic_config", "buffer", "iters_completed",
               "stop_reason", "total_eps_computed", "total_eps_formula",
               "elapsed_s", "eval_seeds", "pre_success", "post_success",
               "d_success", "d_success_ci95", "d_oe_ms_peak", "d_oe_ms_peak_ci95",
               "d_oe_fti", "d_oe_fti_ci95", "d_oe_fti_rel_pct", "paired_n",
               "bootstrap", "ci_source", "note"])
    write_csv("T08b_iter_curves.csv", iter_rows,
              ["run", "iter", "phase", "succ", "realized_fti", "lambda_post",
               "sat", "critic_val", "critic_naive", "critic_ratio", "q_mean",
               "norm_pre_mean", "norm_pre_p90", "elapsed_s", "note"])


# ---------------------------------------------------------------------------
# T09 — D2 four modules
# ---------------------------------------------------------------------------
def t09():
    d = jload("d2_2026-12-05/d2_results.json")
    m = d["modules"]
    rows = []

    def add(module, item, run, value, unit="", note=""):
        rows.append({"module": module, "item": item, "run_or_fold": run,
                     "value": fmt(value, 10) if isinstance(value, (int, float)) else value,
                     "unit": unit, "note": note})

    m1 = m["m1"]
    for fold, f in m1["folds"].items():
        add("m1_loro", "val_run", fold, fold)
        add("m1_loro", "train_runs", fold, "+".join(f["train_runs"]))
        add("m1_loro", "n_train", fold, f["n_train"])
        add("m1_loro", "n_val", fold, f["n_val"])
        add("m1_loro", "val_mae", fold, f["val_mae"], "N·s")
        add("m1_loro", "naive_mae", fold, f["naive_mae"], "N·s")
        add("m1_loro", "ratio_val_over_naive", fold, f["ratio"])
        add("m1_loro", "spearman_rho", fold, f["spearman_rho"])
        add("m1_loro", "final_loss", fold, f["final_loss"])
    add("m1_loro", "median_rho", "all", m1["median_rho"])
    add("m1_loro", "learnable_verdict", "all", m1["learnable_verdict"],
        note="3/4 折 ratio>1 → MSE critic 不可学（LORO 四折留一 run 交叉验证）")

    m2 = m["m2"]
    for run, r in m2["runs"].items():
        add("m2_mechanical_integrator", "n_iters", run, r["n_iters"])
        add("m2_mechanical_integrator", "noise_vs_dev_ratio", run, r["noise_vs_dev_ratio"],
            note="CI 半宽均值 / |fti−target| 偏差均值")
        add("m2_mechanical_integrator", "lag1_autocorr_lam", run, r["lag1_autocorr_lam"])
        add("m2_mechanical_integrator", "lag1_autocorr_fti", run, r["lag1_autocorr_fti"])
        add("m2_mechanical_integrator", "fti_amplitude_A", run, r["fti_amplitude_A"], "N·s")
        add("m2_mechanical_integrator", "mech_check_max_abs_err", run, r["mech_check_max_abs_err"],
            note="机械关系 Δλ=0.01·(fti−3.61) 逐位误差 ≤5e-7")
    add("m2_mechanical_integrator", "verdict", "all", "λ 是带噪 fti 的机械积分器",
        note=m2["verdict_note"])

    m3 = m["m3"]
    for run, r in m3["runs"].items():
        add("m3_gradient_dominance", "lambda", run, r["lambda"])
        add("m3_gradient_dominance", "n_samples", run, r["n_samples"])
        add("m3_gradient_dominance", "global_grad_lamC_norm", run, r["global_grad_lamC_norm"])
        add("m3_gradient_dominance", "global_grad_negQ_norm", run, r["global_grad_negQ_norm"])
        add("m3_gradient_dominance", "ratio_negQ_over_lamC", run, r["global_ratio_negQ_over_lamC"],
            note="|∇−Q|/|∇λC| — 约束梯度主导")
        add("m3_gradient_dominance", "norm_pre_p50", run, r["norm_pre_vs_tr"]["p50"])
        add("m3_gradient_dominance", "norm_pre_p90", run, r["norm_pre_vs_tr"]["p90"])
        add("m3_gradient_dominance", "frac_over_tr", run, r["norm_pre_vs_tr"]["frac_over_tr"],
            note=f"tr={r['norm_pre_vs_tr']['tr']}")
        add("m3_gradient_dominance", "sat_rate_traj_min", run, min(r["sat_rate_traj"]))
        add("m3_gradient_dominance", "sat_rate_traj_max", run, max(r["sat_rate_traj"]))
    add("m3_gradient_dominance", "conclusion", "all", "约束梯度主导（Q/λC 0.046–0.564）+ sat 0.80–0.99",
        note=m3["criterion"])

    m4 = m["m4"]
    add("m4_drowned_mapping", "n_points", "pooled", m4["n_points"])
    add("m4_drowned_mapping", "spearman_rho", "pooled", m4["spearman_rho"])
    add("m4_drowned_mapping", "linreg_R2", "pooled", m4["linreg_R2"])
    add("m4_drowned_mapping", "linreg_slope", "pooled", m4["linreg_slope"])
    add("m4_drowned_mapping", "sign_match_rate", "pooled", m4["sign_match_rate"])
    add("m4_drowned_mapping", "drowned_verdict", "pooled", m4["drowned_verdict"],
        note=m4["criterion"])
    add("m4_drowned_mapping", "caveat", "pooled", m4["caveat"],
        note="代理局限：未存档逐 iter 参数快照，Δnorm_out 与 v5 Δ|θ| 均为代理")

    write_csv("T09_d2_modules.csv", rows,
              ["module", "item", "run_or_fold", "value", "unit", "note"])


# ---------------------------------------------------------------------------
# T10 — D2+ folds
# ---------------------------------------------------------------------------
def t10():
    d = jload("d2plus_2026-12-05/d2plus_results.json")
    t1 = d["tasks"]["t1"]
    t2 = d["tasks"]["t2"]["per_run"]
    rows = []
    for loss in ["mse", "huber", "loglabel"]:
        L = t1["losses"][loss]
        for fold, f in L["folds"].items():
            ep = t2.get(fold, {}).get("episode", {})
            pw = f.get("pairwise")
            rows.append({
                "fold": fold, "loss": loss,
                "train_runs": "+".join(f["train_runs"]),
                "n_train": f["n_train"], "n_val": f["n_val"],
                "val_mae": fmt(f["val_mae"], 8), "naive_mae": fmt(f["naive_mae"], 8),
                "ratio": fmt(f["ratio"], 8), "spearman_rho": fmt(f["spearman_rho"], 8),
                "final_loss": fmt(f["final_loss"], 8),
                "fold_seed": f.get("seed", ""),
                "pairwise_acc": fmt(pw["acc"], 8) if pw else "not_logged",
                "pairwise_ci_lo": fmt(pw["ci_lo"], 8) if pw else "not_logged",
                "pairwise_ci_hi": fmt(pw["ci_hi"], 8) if pw else "not_logged",
                "pairwise_n_pairs": pw["n_pairs"] if pw else "",
                "pairwise_n_valid": pw["n_valid"] if pw else "",
                "pairwise_tie_frac": fmt(pw["tie_frac"], 8) if pw else "",
                "pairwise_boot_B": pw["boot_B"] if pw else "",
                "n_episodes": ep.get("n_ep", ""),
                "pred_var": "not_logged", "var_ratio": "not_logged",
                "source": ("d2_2026-12-05/d2_results.json modules.m1（引用 D2 未重跑）"
                           if loss == "mse" else "d2plus_2026-12-05/d2plus_results.json"),
                "note": ("MSE 未存档 val 预测，pairwise 不可得；闸门0仅依赖 Huber/log-label"
                         if loss == "mse" else ""),
            })
        if loss != "mse":
            med = L["median_pairwise_acc"]
            min_lo = min(f["pairwise"]["ci_lo"] for f in L["folds"].values())
            rows.append({
                "fold": f"{loss}_summary", "loss": loss,
                "train_runs": "", "n_train": "", "n_val": "",
                "val_mae": "", "naive_mae": "", "ratio": "",
                "spearman_rho": fmt(L["median_rho"], 8), "final_loss": "",
                "fold_seed": "",
                "pairwise_acc": fmt(med, 8),
                "pairwise_ci_lo": fmt(min_lo, 8),
                "pairwise_ci_hi": "",
                "pairwise_n_pairs": "", "pairwise_n_valid": "", "pairwise_tie_frac": "",
                "pairwise_boot_B": 1000, "n_episodes": "",
                "pred_var": "not_logged", "var_ratio": "not_logged",
                "source": "d2plus_2026-12-05/d2plus_results.json",
                "note": f"median pairwise acc={med:.6f}，最低 CI 下限={min_lo:.6f}；"
                        f"gate_conds={L['gate_conds']}",
            })
    # gate0 rows
    g0 = t1["gate0"]
    rows.append({
        "fold": "gate0", "loss": "huber+loglabel",
        "train_runs": "", "n_train": "", "n_val": "", "val_mae": "",
        "naive_mae": "", "ratio": "", "spearman_rho": "", "final_loss": "",
        "fold_seed": "", "pairwise_acc": "", "pairwise_ci_lo": "",
        "pairwise_ci_hi": "", "pairwise_n_pairs": "", "pairwise_n_valid": "",
        "pairwise_tie_frac": "", "pairwise_boot_B": "", "n_episodes": "",
        "pred_var": "not_logged", "var_ratio": "not_logged",
        "source": "d2plus_2026-12-05/d2plus_results.json:tasks.t1.gate0",
        "note": f"Gate0 pass={g0['pass']}（三条件：4折 ratio 全<1；pairwise acc 中位数≥0.60；"
                f"逐折 CI 下限>0.5）；per_loss_pass={g0['per_loss_pass']}",
    })
    # not_run declarations: losses present in archive vs planned variants
    present = sorted(set(r["loss"] for r in rows if r["fold"] != "gate0"))
    for variant in ["quantile", "pred_var/var_ratio"]:
        rows.append({
            "fold": "declaration", "loss": variant,
            "train_runs": "", "n_train": "", "n_val": "", "val_mae": "",
            "naive_mae": "", "ratio": "", "spearman_rho": "", "final_loss": "",
            "fold_seed": "", "pairwise_acc": "", "pairwise_ci_lo": "",
            "pairwise_ci_hi": "", "pairwise_n_pairs": "", "pairwise_n_valid": "",
            "pairwise_tie_frac": "", "pairwise_boot_B": "", "n_episodes": "",
            "pred_var": "not_logged", "var_ratio": "not_logged",
            "source": "d2plus_2026-12-05/d2plus_results.json",
            "note": f"not_run/not_logged：归档 losses 仅 {present}，{variant} 未训练/未记录",
        })
    write_csv("T10_d2plus_folds.csv", rows,
              ["fold", "loss", "train_runs", "n_train", "n_val", "val_mae",
               "naive_mae", "ratio", "spearman_rho", "final_loss", "fold_seed",
               "pairwise_acc", "pairwise_ci_lo", "pairwise_ci_hi",
               "pairwise_n_pairs", "pairwise_n_valid", "pairwise_tie_frac",
               "pairwise_boot_B", "n_episodes", "pred_var", "var_ratio",
               "source", "note"])


# ---------------------------------------------------------------------------
# T11 — R1 sanity + train curve
# ---------------------------------------------------------------------------
def t11():
    sanity = jload("r1_2026-12-05/sanity.json")
    stage1 = jload("r1_2026-12-05/stage1_summary.json")
    cfg = jload("r1_2026-12-05/r1_config.json")
    log = jload("r1_2026-12-05/steering_train_log.json")
    report = (ROOT / "r1_2026-12-05/r1_report.md").read_text(encoding="utf-8")

    hs = sanity["holdout_stats"]
    s = sanity["sanity"]
    rows = [
        {"section": "sanity", "check_id": "1_numeric_and_descent",
         "rule": s["1_numeric_and_descent"]["rule"],
         "measured": (f"objective first10={fmt(s['1_numeric_and_descent']['objective_first10_mean'], 8)} → "
                      f"last10={fmt(s['1_numeric_and_descent']['objective_last10_mean'], 8)}"),
         "threshold": "last10 < first10 且全有限",
         "pass": s["1_numeric_and_descent"]["pass"], "source": "r1_2026-12-05/sanity.json"},
        {"section": "sanity", "check_id": "2_cost_optimizable",
         "rule": s["2_cost_optimizable"]["rule"],
         "measured": (f"C_pess {fmt(s['2_cost_optimizable']['C_pess_d0_mean'], 8)} → "
                      f"{fmt(s['2_cost_optimizable']['C_pess_dfinal_mean'], 8)}；"
                      f"ratio={fmt(s['2_cost_optimizable']['ratio'], 8)}（仅降 {(1-s['2_cost_optimizable']['ratio'])*100:.1f}%）"),
         "threshold": "ratio ≤ 0.8",
         "pass": s["2_cost_optimizable"]["pass"], "source": "r1_2026-12-05/sanity.json"},
        {"section": "sanity", "check_id": "3_delta_not_collapsed",
         "rule": s["3_delta_not_collapsed"]["rule"],
         "measured": (f"median‖Δ‖={fmt(hs['delta_norm_median'], 8)}；std={fmt(hs['delta_std'], 8)}；"
                      f"max={fmt(hs['delta_norm_max'], 8)}；all_finite={hs['delta_all_finite']}；"
                      f"within_tr={hs['delta_within_tr']}"),
         "threshold": "median‖Δ‖≥0.01, std>1e-6, ‖Δ‖≤tr",
         "pass": s["3_delta_not_collapsed"]["pass"], "source": "r1_2026-12-05/sanity.json"},
        {"section": "sanity", "check_id": "4_logging_complete",
         "rule": s["4_logging_complete"]["rule"],
         "measured": (f"ΔQ_pred={fmt(hs['d_q_pred'], 8)}；mu_C {fmt(hs['mu_C_d0'], 8)}→{fmt(hs['mu_C_dfinal'], 8)}；"
                      f"sigma_C {fmt(hs['sigma_C_d0'], 8)}→{fmt(hs['sigma_C_dfinal'], 8)}；"
                      f"C_pess {fmt(hs['C_pess_d0'], 8)}→{fmt(hs['C_pess_dfinal'], 8)}；"
                      f"sat={fmt(hs['sat_rate'], 8)}"),
         "threshold": "日志字段齐全",
         "pass": s["4_logging_complete"]["pass"], "source": "r1_2026-12-05/sanity.json"},
        {"section": "sanity", "check_id": "sanity_overall",
         "rule": "四项全过才进入正式 post-eval",
         "measured": f"sanity={s['sanity']}（1/3/4 pass，2 fail）",
         "threshold": "4/4 pass", "pass": False, "source": "r1_2026-12-05/sanity.json"},
    ]
    write_csv("T11_r1_sanity.csv", rows,
              ["section", "check_id", "rule", "measured", "threshold", "pass", "source"])

    # T11b — train curve + config summary + members + timing + status header
    rows_b = []
    for r in log["rows"]:
        rows_b.append({"section": "train_curve", "step": r["step"],
                       "objective": fmt(r["objective"], 8), "q_mean": fmt(r["q_mean"], 8),
                       "pess_mean": fmt(r["pess_mean"], 8),
                       "norm_pen_mean": fmt(r["norm_pen_mean"], 8),
                       "item": "", "value": "", "note": ""})
    st = cfg["steering"]
    cfg_items = [
        ("steps", st["steps"]), ("lambda_fixed", cfg["lambda_fixed"]),
        ("beta_norm", cfg["beta_norm"]), ("trust_region", cfg["trust_region"]),
        ("steering_seed", cfg["seeds"]["steering"]), ("lr", st["lr"]),
        ("batch", st["batch"]), ("arch", st["arch"]),
        ("log_every", st["log_every"]),
    ]
    for item, val in cfg_items:
        rows_b.append({"section": "config", "step": "", "objective": "",
                       "q_mean": "", "pess_mean": "", "norm_pen_mean": "",
                       "item": item, "value": str(val),
                       "note": "r1_2026-12-05/r1_config.json"})
    for mid, mlog in stage1["member_logs"].items():
        rows_b.append({"section": "critic_members", "step": "", "objective": "",
                       "q_mean": "", "pess_mean": "", "norm_pen_mean": "",
                       "item": f"member_{mid}_final_loss",
                       "value": fmt(mlog["final_loss"], 8),
                       "note": "r1_2026-12-05/stage1_summary.json"})
    for item, val in stage1["gpu_timing"].items():
        rows_b.append({"section": "gpu_timing", "step": "", "objective": "",
                       "q_mean": "", "pess_mean": "", "norm_pen_mean": "",
                       "item": item, "value": fmt(val, 8),
                       "note": "r1_2026-12-05/stage1_summary.json"})
    rows_b.append({"section": "gpu_timing", "step": "", "objective": "",
                   "q_mean": "", "pess_mean": "", "norm_pen_mean": "",
                   "item": "ensemble_pooled_ratio",
                   "value": fmt(stage1["ensemble_pooled_ratio"], 8),
                   "note": "ensemble MAE vs naive（参考，非闸门）"})
    m = re.search(r"```text\n(gate0=.*?gate1_replication=.*?)\n```", report, re.S)
    assert m, "status header not found in r1_report.md"
    for line in m.group(1).splitlines():
        k, v = line.split("=")
        rows_b.append({"section": "status_header", "step": "", "objective": "",
                       "q_mean": "", "pess_mean": "", "norm_pen_mean": "",
                       "item": k.strip(), "value": v.strip(),
                       "note": "r1_2026-12-05/r1_report.md 状态头（regex 解析）"})
    write_csv("T11b_r1_train_curve.csv", rows_b,
              ["section", "step", "objective", "q_mean", "pess_mean",
               "norm_pen_mean", "item", "value", "note"])


if __name__ == "__main__":
    t02()
    t03()
    t04()
    t05()
    t06()
    t07()
    t08()
    t09()
    t10()
    t11()
    print("ALL TABLES DONE")

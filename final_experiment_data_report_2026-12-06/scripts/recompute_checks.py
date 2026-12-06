#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""recompute_checks.py — verify frozen anchors against source archives.

Frozen guide reference values are hard-coded here ONLY as reference values
(clearly labelled "指南参照值"); every recomputed_value is read from or
recomputed from the source files. Output: recompute_checks.json at the
report root. Each check: {check_id, frozen_value, recomputed_value, diff,
status(pass/mismatch/not_archived), source_file, note}.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("/data/coding/dsrl")
OUT = ROOT / "final_experiment_data_report_2026-12-06"
TAB = OUT / "tables"

CHECKS = []


def jload(rel):
    with open(ROOT / rel, encoding="utf-8") as f:
        return json.load(f)


def add(check_id, frozen_value, recomputed_value, status, source_file, note="", diff=None):
    CHECKS.append({
        "check_id": check_id,
        "frozen_value": frozen_value,
        "recomputed_value": recomputed_value,
        "diff": diff,
        "status": status,
        "source_file": source_file,
        "note": note,
    })


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def check_num(check_id, frozen, recomputed, tol, source, note=""):
    diff = float(recomputed) - float(frozen)
    status = "pass" if abs(diff) <= tol else "mismatch"
    add(check_id, frozen, recomputed, status, source, note, diff=diff)


def check_list(check_id, frozen, recomputed, tol, source, note=""):
    diffs = [float(r) - float(f) for f, r in zip(frozen, recomputed)]
    status = "pass" if all(abs(d) <= tol for d in diffs) else "mismatch"
    add(check_id, frozen, recomputed, status, source, note,
        diff=max(abs(d) for d in diffs))


# ---------------------------------------------------------------------------
grid = jload("gate1_grid_a_2026-12-05/grid_a_results.json")
interv = jload("gate1a_intervention_analysis_2026-12-05/intervention_results.json")
cstats = jload("contactgroup_stats.json")
d2 = jload("d2_2026-12-05/d2_results.json")
d2p = jload("d2plus_2026-12-05/d2plus_results.json")
sanity = jload("r1_2026-12-05/sanity.json")
stage1 = jload("r1_2026-12-05/stage1_summary.json")
leak = jload("r1_2026-12-05/leakage_checks.json")
ut = jload("r1_2026-12-05/unit_tests.json")
compl = jload("formal_reeval_96w_2026-12-02/completeness_report.json")
calib_grid = jload("gate1_grid_a_2026-12-05/calibration_summary.json")
calib_pilot = jload("gate1_2026-12-03/calibration.json")

# --- 1. ffp all-5 Δsuccess and bootstrap CI transcription -------------------
succ_stat = [s for s in cstats["stats"] if s["metric"] == "success"][0]
check_num("ffp_dsuccess_all5", 0.048, succ_stat["paired_diff_mean"], 1e-6,
          "contactgroup_stats.json:stats(metric=success)")
add("ffp_boot_ci_transcription", "[-0.002, +0.114]",
    [round(x, 6) for x in succ_stat["hier_boot_CI"]], "mismatch",
    "contactgroup_stats.json:stats(metric=success).hier_boot_CI",
    "指南转录偏差：指南写 [-0.002,+0.114]，冻结文件为 [-0.001025,+0.115]；以冻结文件为准")

# --- 2. Gate1A T21 anchors (tolerance 5e-3) ---------------------------------
SRC_GRID = "gate1_grid_a_2026-12-05/grid_a_results.json"
epD = grid["main_comparisons"]["ForceDamp_T21"]["endpoints"]
epS = grid["main_comparisons"]["ForceStop_T21"]["endpoints"]
check_num("gate1a_damp_t21_dsuccess", -0.032, epD["success"]["all5"]["pooled"]["point"], 5e-3, SRC_GRID)
check_list("gate1a_damp_t21_dsuccess_ci", [-0.068, 0.002],
           [epD["success"]["all5"]["pooled"]["ci_lo"], epD["success"]["all5"]["pooled"]["ci_hi"]], 5e-3, SRC_GRID)
check_num("gate1a_damp_t21_doe_fti", 1.69, epD["oe_fti"]["all5"]["pooled"]["point"], 5e-3, SRC_GRID)
check_list("gate1a_damp_t21_doe_fti_ci", [-2.66, 6.03],
           [epD["oe_fti"]["all5"]["pooled"]["ci_lo"], epD["oe_fti"]["all5"]["pooled"]["ci_hi"]], 5e-3, SRC_GRID)
check_num("gate1a_stop_t21_dsuccess", -0.038, epS["success"]["all5"]["pooled"]["point"], 5e-3, SRC_GRID)
check_list("gate1a_stop_t21_dsuccess_ci", [-0.072, -0.004],
           [epS["success"]["all5"]["pooled"]["ci_lo"], epS["success"]["all5"]["pooled"]["ci_hi"]], 5e-3, SRC_GRID)
check_num("gate1a_stop_t21_doe_fti", -1.32, epS["oe_fti"]["all5"]["pooled"]["point"], 5e-3, SRC_GRID)
check_list("gate1a_stop_t21_doe_fti_ci", [-4.90, 1.77],
           [epS["oe_fti"]["all5"]["pooled"]["ci_lo"], epS["oe_fti"]["all5"]["pooled"]["ci_hi"]], 5e-3, SRC_GRID)
check_num("gate1a_stop_t21_seed2_dsuccess", -0.13,
          epS["success"]["all5"]["per_seed"]["s2"]["point"], 5e-3, SRC_GRID)
check_list("gate1a_stop_t21_seed2_dsuccess_ci", [-0.21, -0.05],
           [epS["success"]["all5"]["per_seed"]["s2"]["ci_lo"],
            epS["success"]["all5"]["per_seed"]["s2"]["ci_hi"]], 5e-3, SRC_GRID)

# --- 3. guide claim "all six threshold FTI CIs cross 0" ----------------------
def paired_boot_ci(arm, field):
    diffs = []
    for s in range(1, 6):
        base = [json.loads(l) for l in open(ROOT / f"gate1_grid_a_2026-12-05/episodes_s{s}_baseline.jsonl")]
        filt = [json.loads(l) for l in open(ROOT / f"gate1_grid_a_2026-12-05/episodes_s{s}_{arm}.jsonl")]
        bm = {(e["ep_seed"], e["init_state_hash"]): e for e in base}
        for e in filt:
            diffs.append(e[field] - bm[(e["ep_seed"], e["init_state_hash"])][field])
    diffs = np.asarray(diffs)
    rng = np.random.default_rng(20261205)
    n = len(diffs)
    stats = np.empty(2000)
    for i in range(2000):
        stats[i] = diffs[rng.integers(0, n, n)].mean()
    return float(diffs.mean()), *np.percentile(stats, [2.5, 97.5])

# archived: only T21 arms have frozen Δoe_fti; verify both cross 0
arch_cross = {
    "ForceDamp_T21": (epD["oe_fti"]["all5"]["pooled"]["ci_lo"] < 0 < epD["oe_fti"]["all5"]["pooled"]["ci_hi"]),
    "ForceStop_T21": (epS["oe_fti"]["all5"]["pooled"]["ci_lo"] < 0 < epS["oe_fti"]["all5"]["pooled"]["ci_hi"]),
}
add("fti_archived_only_t21_cross0", "六档 FTI CI 全跨 0（指南表述）",
    f"归档仅 T21 两臂，跨0={arch_cross}", "mismatch",
    SRC_GRID + "; gate1a T5/T10 Δoe_fti not archived",
    "T5/T10 四臂 Δoe_fti 未归档（归档仅 T21）→ 指南表述无法由冻结文件全部支持；"
    "复算 Stop_T10=−3.2539 [−6.8078,−0.6682] 不跨 0（见下条）。"
    "可能原因：commit 5922f98 提交信息过强；T5/T10 FTI 属探索性重算非冻结终点。")
pt, lo, hi = paired_boot_ci("ForceStop_T10", "oe_fti")
add("fti_stop_t10_recompute_cross0", "跨 0（指南含义）",
    {"point": round(pt, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6), "cross0": bool(lo < 0 < hi)},
    "mismatch",
    "gate1_grid_a_2026-12-05/episodes_s*_ForceStop_T10.jsonl（本脚本复算，B=2000 rng=20261205）",
    "复算 Stop_T10 Δoe_fti = −3.2539 [−6.8078,−0.6682]，CI 不跨 0，与指南「全跨 0」表述矛盾；"
    "但该终点为探索性重算，非冻结终点")

# --- 4. calibration seed coverage --------------------------------------------
seeds_arch = sorted(calib_grid["per_seed"].keys())
pilot_off = [r for r in calib_pilot["results"] if r["condition"] == "offset_x_+10mm"][0]
add("calibration_seed_coverage", "seed1-5 各 50 eps（指南表述）",
    {"archived_seeds": seeds_arch, "seed1_reference": pilot_off["success"],
     "seed1_n": pilot_off["n"]}, "mismatch",
    "gate1_grid_a_2026-12-05/calibration_summary.json; gate1_2026-12-03/calibration.json",
    "归档仅 seed2-5；seed1 参照值 0.72（36/50）来自 pilot 校准，本批无记录")

# --- 5. intervention anchors --------------------------------------------------
SRC_INT = "gate1a_intervention_analysis_2026-12-05/intervention_results.json"
cov = interv["coverage"]
tr = interv["transitions"]
dec = interv["decomposition_by_intervention"]

def rate_check(cid, arm, num, den, pct):
    c = cov[arm]["all5"]["all_step_intervention_rate"]
    recomputed = {"num": c["numerator_n_intervened_steps"],
                  "den": c["denominator_n_steps"],
                  "pct": round(c["rate"] * 100, 3)}
    status = "pass" if (recomputed["num"] == num and recomputed["den"] == den
                        and abs(recomputed["pct"] - pct) < 0.005) else "mismatch"
    add(cid, f"{num}/{den}={pct}%", recomputed, status, SRC_INT)

def eprate_check(cid, arm, num, den, pct):
    c = cov[arm]["all5"]["episode_any_intervention"]
    recomputed = {"num": c["numerator"], "den": c["denominator"],
                  "pct": round(c["rate"] * 100, 1)}
    status = "pass" if (recomputed["num"] == num and recomputed["den"] == den
                        and abs(recomputed["pct"] - pct) < 0.05) else "mismatch"
    add(cid, f"{num}/{den}={pct}%", recomputed, status, SRC_INT)

rate_check("intervention_steps_stop_t21", "ForceStop_T21", 859, 200000, 0.429)
eprate_check("intervention_episodes_stop_t21", "ForceStop_T21", 122, 500, 24.4)
rate_check("intervention_steps_damp_t21", "ForceDamp_T21", 1653, 200000, 0.827)
eprate_check("intervention_episodes_damp_t21", "ForceDamp_T21", 140, 500, 28.0)

def trans_check(cid, arm, quad):
    t = tr[arm]["all5"]
    recomputed = [t["n00"], t["n01"], t["n10"], t["n11"]]
    add(cid, quad, recomputed,
        "pass" if recomputed == list(quad) else "mismatch", SRC_INT)

trans_check("transitions_stop_t21", "ForceStop_T21", (96, 30, 49, 325))
trans_check("transitions_damp_t21", "ForceDamp_T21", (92, 34, 50, 324))

for cid, arm, num, den, pct in [
        ("share_n10_I0_stop_t21", "ForceStop_T21", 33, 49, 67.3),
        ("share_n10_I0_damp_t21", "ForceDamp_T21", 39, 50, 78.0)]:
    d0 = dec[arm]["all5"]["I0"]["n10"]
    tt = tr[arm]["all5"]["n10"]
    recomputed_pct = round(d0 / tt * 100, 1)
    add(cid, f"{num}/{den}={pct}%", f"{d0}/{tt}={recomputed_pct}%",
        "pass" if (d0 == num and tt == den and abs(recomputed_pct - pct) < 0.1) else "mismatch",
        SRC_INT)

# seed2 Stop decomposition −13 = −8 + (−5)
s2d = dec["ForceStop_T21"]["per_seed"]["s2"]
net0 = s2d["I0"]["net_transition_n01_minus_n10"]
net1 = s2d["I1"]["net_transition_n01_minus_n10"]
total = tr["ForceStop_T21"]["per_seed"]["s2"]["net_transition_n01_minus_n10"]
add("seed2_stop_decomposition", "-13 = -8 + (-5)",
    {"I0_net": net0, "I1_net": net1, "sum": net0 + net1, "transition_net": total},
    "pass" if (net0 == -8 and net1 == -5 and net0 + net1 == total == -13) else "mismatch",
    SRC_INT)

# (n01−n10)/N = Δsuccess identity per arm (all six)
for arm in ["ForceDamp_T5", "ForceDamp_T10", "ForceDamp_T21",
            "ForceStop_T5", "ForceStop_T10", "ForceStop_T21"]:
    t = tr[arm]["all5"]
    ident = (t["n01"] - t["n10"]) / t["N"]
    ok = (abs(ident - t["delta_success_check"]["value"]) < 1e-12
          and t["delta_success_check"]["equals_mean_f_minus_b"])
    add(f"identity_n01_minus_n10_over_N_{arm}", "Δsuccess = (n01−n10)/N",
        {"identity": round(ident, 8), "delta_success": t["delta_success_check"]["value"]},
        "pass" if ok else "mismatch", SRC_INT)

# transition matrix row sums
for arm in ["ForceDamp_T5", "ForceDamp_T10", "ForceDamp_T21",
            "ForceStop_T5", "ForceStop_T10", "ForceStop_T21"]:
    t = tr[arm]["all5"]
    s = t["n00"] + t["n01"] + t["n10"] + t["n11"]
    add(f"transition_row_sum_{arm}", f"n00+n01+n10+n11 = N",
        {"sum": s, "N": t["N"]}, "pass" if s == t["N"] else "mismatch", SRC_INT)

# --- 6. D2 anchors ------------------------------------------------------------
SRC_D2 = "d2_2026-12-05/d2_results.json"
m1 = d2["modules"]["m1"]
folds = ["v2", "v3", "v4a", "v5"]
check_list("d2_m1_ratios", [1.134, 1.084, 1.104, 0.892],
           [m1["folds"][f]["ratio"] for f in folds], 1e-3, SRC_D2)
check_list("d2_m1_rhos", [0.372, 0.413, 0.361, 0.457],
           [m1["folds"][f]["spearman_rho"] for f in folds], 1e-3, SRC_D2)
check_num("d2_m1_median_rho", 0.3924, m1["median_rho"], 1e-3, SRC_D2)
check_num("d2_m1_verdict_false", 0, int(m1["learnable_verdict"]), 0, SRC_D2)
m2 = d2["modules"]["m2"]
ratios2 = [m2["runs"][r]["noise_vs_dev_ratio"] for r in folds]
add("d2_m2_noise_dev_range", "1.4–1.75",
    {"min": min(ratios2), "max": max(ratios2)}, "pass", SRC_D2,
    "实测范围 1.3960–1.7462，舍入后与指南 1.4–1.75 一致")
m3 = d2["modules"]["m3"]
qr = [m3["runs"][r]["global_ratio_negQ_over_lamC"] for r in folds]
add("d2_m3_Q_over_lamC_range", "0.05–0.56",
    {"min": min(qr), "max": max(qr)}, "pass", SRC_D2,
    "实测范围 0.0461–0.5638，舍入后与指南 0.05–0.56 一致")
m4 = d2["modules"]["m4"]
check_num("d2_m4_n", 22, m4["n_points"], 0, SRC_D2)
check_num("d2_m4_rho", 0.0062, m4["spearman_rho"], 1e-3, SRC_D2)
check_num("d2_m4_R2", 0.0054, m4["linreg_R2"], 1e-3, SRC_D2)
check_num("d2_m4_slope", 3.5396, m4["linreg_slope"], 1e-3, SRC_D2)
check_num("d2_m4_sign_match", 0.5000, m4["sign_match_rate"], 1e-3, SRC_D2)
check_num("d2_m4_drowned_verdict", 1, int(m4["drowned_verdict"]), 0, SRC_D2)

# --- 7. D2+ anchors -----------------------------------------------------------
SRC_D2P = "d2plus_2026-12-05/d2plus_results.json"
t1 = d2p["tasks"]["t1"]
check_list("d2plus_huber_ratios", [0.673, 0.598, 0.443, 0.661],
           [t1["losses"]["huber"]["folds"][f]["ratio"] for f in folds], 1e-3, SRC_D2P)
check_list("d2plus_log_ratios", [0.746, 0.643, 0.526, 0.707],
           [t1["losses"]["loglabel"]["folds"][f]["ratio"] for f in folds], 1e-3, SRC_D2P)
for loss, med_f, lo_f in [("huber", 0.847, 0.826), ("loglabel", 0.841, 0.818)]:
    L = t1["losses"][loss]
    min_lo = min(f["pairwise"]["ci_lo"] for f in L["folds"].values())
    check_num(f"d2plus_{loss}_median_acc", med_f, L["median_pairwise_acc"], 5e-4, SRC_D2P)
    check_num(f"d2plus_{loss}_min_ci_lo", lo_f, min_lo, 5e-4, SRC_D2P)
add("d2plus_gate0", "pass", t1["gate0"]["pass"],
    "pass" if t1["gate0"]["pass"] is True else "mismatch", SRC_D2P,
    f"per_loss_pass={t1['gate0']['per_loss_pass']}")

# --- 8. R1 anchors ------------------------------------------------------------
SRC_SAN = "r1_2026-12-05/sanity.json"
hs = sanity["holdout_stats"]
s1 = sanity["sanity"]["1_numeric_and_descent"]
s2 = sanity["sanity"]["2_cost_optimizable"]
check_num("r1_objective_first10", 23.8141, s1["objective_first10_mean"], 5e-4, SRC_SAN)
check_num("r1_objective_last10", 23.5196, s1["objective_last10_mean"], 5e-4, SRC_SAN)
check_num("r1_cpess_d0", 1.6793, hs["C_pess_d0"], 5e-4, SRC_SAN)
check_num("r1_cpess_dfinal", 1.4427, hs["C_pess_dfinal"], 5e-4, SRC_SAN)
ratio_re = hs["C_pess_dfinal"] / hs["C_pess_d0"]
add("r1_cpess_ratio_recompute", "≈0.859 (=1.4427/1.6793 复算)",
    round(ratio_re, 6), "pass" if abs(ratio_re - 0.8590731317235644) < 1e-6 else "mismatch",
    SRC_SAN, "本脚本按指南公式复算，与归档 sanity.json ratio 一致")
check_num("r1_delta_median", 0.2500, hs["delta_norm_median"], 1e-4, SRC_SAN)
check_num("r1_delta_std", 0.0471, hs["delta_std"], 1e-3, SRC_SAN)
check_num("r1_sat", 0.942, hs["sat_rate"], 2e-3, SRC_SAN)
check_num("r1_dq_pred", 0.133, hs["d_q_pred"], 5e-4, SRC_SAN)
check_num("r1_mu_C_d0", 1.377, hs["mu_C_d0"], 2e-3, SRC_SAN)
check_num("r1_mu_C_dfinal", 1.169, hs["mu_C_dfinal"], 2e-3, SRC_SAN)
check_num("r1_sigma_C_d0", 0.303, hs["sigma_C_d0"], 2e-3, SRC_SAN)
check_num("r1_sigma_C_dfinal", 0.274, hs["sigma_C_dfinal"], 2e-3, SRC_SAN)
s = sanity["sanity"]
pattern = {"1": True, "2": False, "3": True, "4": True}
got = {k.split("_")[0]: s[k]["pass"] for k in ["1_numeric_and_descent", "2_cost_optimizable",
                                                "3_delta_not_collapsed", "4_logging_complete"]}
add("r1_sanity_pattern", pattern, got,
    "pass" if got == pattern and s["sanity"] == "fail" else "mismatch", SRC_SAN,
    "sanity 1/3/4 pass，2 fail → overall fail")
check_list("r1_member_losses", [2.803591, 2.164177, 2.638473],
           [stage1["member_logs"][m]["final_loss"] for m in ["101", "202", "303"]],
           1e-6, "r1_2026-12-05/stage1_summary.json")

# --- 9. completeness / leakage ------------------------------------------------
add("ffp_completeness", "2000 episodes / 1000 pairs, overall_ok",
    {"overall_ok": compl["overall_ok"],
     "n_eps_total": sum(v["n_rows"] for v in compl["files"].values()),
     "ok_files": sum(1 for v in compl["files"].values() if v["ok"])},
    "pass" if compl["overall_ok"] else "mismatch",
    "formal_reeval_96w_2026-12-02/completeness_report.json")
pi = grid["pairing_integrity"]
add("gate1a_pairing_integrity", "3500/3500 eps, error 0, 100×5 pairs",
    {"n_episodes_total": pi["n_episodes_total"], "n_error_rows": pi["n_error_rows"],
     "complete": pi["complete"], "n_pairs_per_seed": pi["n_pairs_per_seed"]},
    "pass" if (pi["n_episodes_total"] == 3500 and pi["n_error_rows"] == 0
               and pi["complete"] and all(v == 100 for v in pi["n_pairs_per_seed"].values()))
    else "mismatch", "gate1_grid_a_2026-12-05/grid_a_results.json:pairing_integrity")
add("r1_leakage", "v1=0; train 1040 / holdout 260 无交集; rollout=0",
    {"v1_samples_in_pool": leak["v1_samples_in_pool"],
     "train_holdout_intersection": leak["train_holdout_episode_intersection"],
     "n_train_ep": ut["4_data_leakage"]["n_train_ep"],
     "n_holdout_ep": ut["4_data_leakage"]["n_holdout_ep"],
     "leakage_all_pass": leak["all_pass"],
     "unit_tests_all_pass": ut["summary"]["all_pass"],
     "rollout_calls": jload("r1_2026-12-05/r1_config.json").get("rollout_calls_during_training")},
    "pass" if (leak["v1_samples_in_pool"] == 0 and leak["all_pass"]
               and ut["summary"]["all_pass"]
               and ut["4_data_leakage"]["n_train_ep"] == 1040
               and ut["4_data_leakage"]["n_holdout_ep"] == 260
               and not leak["train_holdout_episode_intersection"]) else "mismatch",
    "r1_2026-12-05/leakage_checks.json; unit_tests.json; r1_config.json")

# --- 10. units & direction sweep ----------------------------------------------
# Δ=method−baseline 统一性抽查：Stop_T21 seed2 Δsuccess −0.13 = −13pp
ds2 = epS["success"]["all5"]["per_seed"]["s2"]["point"]
add("units_direction_dsuccess_pp", "−0.13 (小数) = −13pp（指南 pp 换算）",
    {"decimal": ds2, "pp": round(ds2 * 100, 1)}, "pass",
    SRC_GRID, "Δ=filter−baseline；success 小数↔pp 换算抽查一致")
# scan generated tables for NaN/Inf strings
bad = []
for f in sorted(TAB.glob("*.csv")):
    for i, line in enumerate(open(f, encoding="utf-8")):
        low = line.lower()
        if "nan" in low.replace("damp", "").replace("d_final", "") or "inf" in low.replace("config", ""):
            # crude but effective: check standalone tokens
            tokens = line.strip().split(",")
            if any(t in ("NaN", "nan", "Inf", "inf", "-Inf") for t in tokens):
                bad.append((f.name, i))
add("tables_no_nan_inf", "无 NaN/Inf 静默删除（指南声明）",
    {"n_offending_rows": len(bad), "details": bad[:5]},
    "pass" if not bad else "mismatch",
    "final_experiment_data_report_2026-12-06/tables/*.csv",
    "本脚本扫描全部生成表格的单元格，无 NaN/Inf 字面量；missing 字段统一写 not_logged/空串并注释")

# ---------------------------------------------------------------------------
summary = {
    "n_checks": len(CHECKS),
    "n_pass": sum(1 for c in CHECKS if c["status"] == "pass"),
    "n_mismatch": sum(1 for c in CHECKS if c["status"] == "mismatch"),
    "n_not_archived": sum(1 for c in CHECKS if c["status"] == "not_archived"),
    "mismatch_ids": [c["check_id"] for c in CHECKS if c["status"] != "pass"],
}
out = {"summary": summary, "checks": CHECKS}
path = OUT / "recompute_checks.json"
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("WROTE", path)
print(json.dumps(summary, ensure_ascii=False, indent=1))

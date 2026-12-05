#!/usr/bin/env python3
"""Gate 1 A 全网格诊断分析（配对协议 + PROTOCOL_AMENDMENT.md 锁定判据）。

输入：episodes_s{1..5}_{arm}.jsonl（35 文件 × 100 eps）
输出：grid_a_results.json（全部数值），供 GRID_A_REPORT.md 生成使用。

判据（冻结，不得改）：
- 主比较：ForceDamp_T21 / ForceStop_T21 vs baseline（+10mm 统一）。
- 共同主要终点：配对 Δsuccess（paired bootstrap 95% CI，B=2000，rng seed=20261205，
  百分位法；CI 下限 > -0.05 才可称非劣）；配对 Δoe_fti（无等效界，CI 跨 0 只能写
  「未检测到一致变化」）。
- 次要终点：Δoe_ms_peak、Δfirst_success_env_step、越限步数、干预率（全步/接触步）、
  无效触发率；六档全部报告。
- 分析集：all-5（逐 seed + 池化配对）、seeds1-4 敏感性、seed5 单独（calibration_out_of_range）。
- 异质：逐 seed 配对 Δsuccess CI95 上限 < 0 → 该 seed 一致代价；≥1 seed → 臂结论降级。
"""
import json, os, sys
import numpy as np

OUTDIR = os.path.dirname(os.path.abspath(__file__))
SEEDS = [1, 2, 3, 4, 5]
ARMS = ["baseline", "ForceDamp_T5", "ForceDamp_T10", "ForceDamp_T21",
        "ForceStop_T5", "ForceStop_T10", "ForceStop_T21"]
FILTER_ARMS = [a for a in ARMS if a != "baseline"]
MAIN_ARMS = ["ForceDamp_T21", "ForceStop_T21"]
ARM_THRESHOLD = {"ForceDamp_T5": 5, "ForceDamp_T10": 10, "ForceDamp_T21": 21,
                 "ForceStop_T5": 5, "ForceStop_T10": 10, "ForceStop_T21": 21}
EXPECTED_EPS = list(range(50000, 50100))
B = 2000
RNG_SEED = 20261205
NI_MARGIN = -0.05
CALIB_50 = list(range(50000, 50050))  # s2-5 calibration 子集（50000-50049）
CALIB_EXPECT = {"s1": 0.72, "s2": 0.60, "s3": 0.74, "s4": 0.78, "s5": 0.84}

# ============ 1. 加载 ============
data = {}   # (seed, arm) -> {ep_seed: row}
load_errors = []
for s in SEEDS:
    for arm in ARMS:
        path = os.path.join(OUTDIR, f"episodes_s{s}_{arm}.jsonl")
        d = {}
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                if "error" in row:
                    load_errors.append({"seed": s, "arm": arm, "ep_seed": row.get("ep_seed"),
                                        "error": row["error"]})
                d[row["ep_seed"]] = row
        data[(s, arm)] = d

# ============ 2. 配对完整性验证 ============
pairing = {"n_files": 0, "n_episodes_total": 0, "error_rows": load_errors,
           "file_issues": [], "hash_mismatch": [], "missing_pairs": [],
           "complete": True}
for s in SEEDS:
    for arm in ARMS:
        d = data[(s, arm)]
        pairing["n_files"] += 1
        pairing["n_episodes_total"] += len(d)
        missing = sorted(set(EXPECTED_EPS) - set(d.keys()))
        extra = sorted(set(d.keys()) - set(EXPECTED_EPS))
        if missing or extra or len(d) != 100:
            pairing["file_issues"].append({"seed": s, "arm": arm, "n": len(d),
                                           "missing": missing, "extra": extra})
            pairing["complete"] = False
for s in SEEDS:
    for ep in EXPECTED_EPS:
        rows = [data[(s, arm)].get(ep) for arm in ARMS]
        if any(r is None for r in rows):
            pairing["missing_pairs"].append({"seed": s, "ep_seed": ep,
                "missing_arms": [arm for arm, r in zip(ARMS, rows) if r is None]})
            pairing["complete"] = False
            continue
        hashes = {r["init_state_hash"] for r in rows}
        if len(hashes) != 1:
            pairing["hash_mismatch"].append({"seed": s, "ep_seed": ep,
                "hashes": {arm: r["init_state_hash"] for arm, r in zip(ARMS, rows)}})
            pairing["complete"] = False
pairing["n_pairs_per_seed"] = {str(s): sum(1 for ep in EXPECTED_EPS
        if all(ep in data[(s, arm)] for arm in ARMS)) for s in SEEDS}
pairing["n_error_rows"] = len(load_errors)

# ============ 3. baseline 自身 sanity ============
baseline_sanity = {"note": "s2-5 本次 100 eps 的 eval seed 池包含 calibration 的 50 eps "
                           "(50000-50049)；policy 采样 deterministic=False，子集均值不要求逐点复现。",
                   "per_seed": {}}
for s in SEEDS:
    d = data[(s, "baseline")]
    succ100 = [d[ep]["success_native"] for ep in EXPECTED_EPS]
    sub = [d[ep]["success_native"] for ep in CALIB_50 if ep in d]
    entry = {"success_mean_100": float(np.mean(succ100)),
             "n_100": len(succ100),
             "calibration_expected": CALIB_EXPECT[f"s{s}"]}
    if s >= 2:
        entry["success_mean_calib_subset50"] = float(np.mean(sub))
        entry["calibration_50_mean"] = CALIB_EXPECT[f"s{s}"]
    if s == 5:
        entry["flag"] = "calibration_out_of_range"
    baseline_sanity["per_seed"][f"s{s}"] = entry
# ge_flag（独立失效模式，单列，不混入主指标）
baseline_sanity["ge_flag_counts"] = {f"s{s}": int(sum(data[(s, "baseline")][ep]["ge_flag"]
        for ep in EXPECTED_EPS)) for s in SEEDS}

# ============ 4. 配对差值构造 ============
def base_exceed_at_T(s, ep, T):
    """baseline 行未记 exceed_steps；从 steps 逐步 oe_sum（字段1）按阈值 T 重算。"""
    return int(sum(1 for st in data[(s, "baseline")][ep]["steps"] if st[1] > T))

def pair_diffs(s, arm, endpoint):
    """返回该 (seed, arm) 100 对的配对差值数组。first_success 只用双方均成功的对。"""
    diffs, meta = [], {}
    T = ARM_THRESHOLD[arm]
    for ep in EXPECTED_EPS:
        a, b = data[(s, arm)][ep], data[(s, "baseline")][ep]
        if endpoint == "success":
            diffs.append(a["success_native"] - b["success_native"])
        elif endpoint == "oe_fti":
            diffs.append(a["oe_fti"] - b["oe_fti"])
        elif endpoint == "oe_ms_peak":
            diffs.append(a["oe_ms_peak"] - b["oe_ms_peak"])
        elif endpoint == "first_success_env_step":
            if a["first_success_env_step"] is not None and b["first_success_env_step"] is not None:
                diffs.append(a["first_success_env_step"] - b["first_success_env_step"])
        elif endpoint == "exceed_steps":
            diffs.append(a["exceed_steps"] - base_exceed_at_T(s, ep, T))
    meta["n_pairs_used"] = len(diffs)
    return np.array(diffs, dtype=float), meta

def boot_ci(diffs):
    """配对 bootstrap：百分位法 95% CI，B=2000，rng seed=20261205（每次调用独立可复现）。"""
    n = len(diffs)
    if n == 0:
        return {"point": None, "ci_lo": None, "ci_hi": None, "n_pairs": 0, "B": B, "rng_seed": RNG_SEED}
    rng = np.random.default_rng(RNG_SEED)
    point = float(diffs.mean())
    idx = rng.integers(0, n, size=(B, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"point": point, "ci_lo": float(lo), "ci_hi": float(hi),
            "n_pairs": n, "B": B, "rng_seed": RNG_SEED, "method": "paired bootstrap percentile"}

# ============ 5. 主终点 + 次要终点 ============
def pooled_diffs(arm, endpoint, seeds):
    """跨 seed 池化：配对单元仍为 (seed, ep_seed)，逐对差值直接拼接。"""
    arr, n_tot = [], 0
    for s in seeds:
        d, m = pair_diffs(s, arm, endpoint)
        arr.append(d); n_tot += m["n_pairs_used"]
    return (np.concatenate(arr) if arr else np.array([])), {"n_pairs_used": n_tot}

def endpoint_block(arm, endpoint, seeds):
    """逐 seed + 池化，一套结构。"""
    out = {"per_seed": {}}
    for s in seeds:
        d, m = pair_diffs(s, arm, endpoint)
        r = boot_ci(d); r.update(m)
        out["per_seed"][f"s{s}"] = r
    d, m = pooled_diffs(arm, endpoint, seeds)
    r = boot_ci(d); r.update(m)
    out["pooled"] = r
    return out

results = {"protocol": "PROTOCOL_AMENDMENT.md（2026-12-05，结果可见前冻结）",
           "bootstrap": {"B": B, "rng_seed": RNG_SEED, "method": "paired percentile 95% CI"},
           "ni_margin": NI_MARGIN,
           "pairing_integrity": pairing,
           "baseline_sanity": baseline_sanity,
           "main_comparisons": {}, "secondary": {}, "heterogeneity": {},
           "intervention_stats": {}, "ge_flag_by_arm": {}}

ANALYSIS_SETS = {"all5": SEEDS, "seeds1_4": [1, 2, 3, 4]}

# --- 主比较：Δsuccess + Δoe_fti ---
for arm in MAIN_ARMS:
    blk = {"endpoints": {}}
    for ep_name in ["success", "oe_fti"]:
        blk["endpoints"][ep_name] = {k: endpoint_block(arm, ep_name, v)
                                     for k, v in ANALYSIS_SETS.items()}
        # seed5 单独展示
        blk["endpoints"][ep_name]["seed5_solo"] = {
            "flag": "calibration_out_of_range",
            **endpoint_block(arm, ep_name, [5])["per_seed"]["s5"]}
    # 非劣判定（all-5 池化 + 逐 seed）
    suc_all5 = blk["endpoints"]["success"]["all5"]["pooled"]
    blk["noninferiority_all5"] = {
        "margin": NI_MARGIN,
        "ci_lo": suc_all5["ci_lo"],
        "pass": bool(suc_all5["ci_lo"] is not None and suc_all5["ci_lo"] > NI_MARGIN),
        "wording": ("非劣（CI 下限 > -0.05）" if (suc_all5["ci_lo"] or -9) > NI_MARGIN
                    else "未排除小幅代价")}
    # 异质判定
    het = []
    for s in SEEDS:
        r = blk["endpoints"]["success"]["all5"]["per_seed"][f"s{s}"]
        if r["ci_hi"] is not None and r["ci_hi"] < 0:
            het.append(s)
    blk["heterogeneous_seeds"] = het
    blk["conclusion_grade"] = ("多数 seed 上近似中性（存在一致代价 seed）" if het
                               else "逐 seed 未见一致代价")
    results["main_comparisons"][arm] = blk
    results["heterogeneity"][arm] = {"consistent_cost_seeds": het,
        "rule": "逐 seed 配对 Δsuccess CI95 上限 < 0 → 该 seed 一致代价",
        "per_seed_ci": {f"s{s}": [blk["endpoints"]["success"]["all5"]["per_seed"][f"s{s}"]["ci_lo"],
                                  blk["endpoints"]["success"]["all5"]["per_seed"][f"s{s}"]["ci_hi"]]
                        for s in SEEDS}}

# --- 次要终点：六档全报 ---
for arm in FILTER_ARMS:
    sec = {}
    for ep_name in ["oe_ms_peak", "first_success_env_step", "exceed_steps"]:
        sec[ep_name] = {k: endpoint_block(arm, ep_name, v) for k, v in ANALYSIS_SETS.items()}
    results["secondary"][arm] = sec

# --- 干预/越限统计（臂侧描述量，逐 seed + all-5 池化）---
for arm in FILTER_ARMS:
    per_seed = {}
    for s in SEEDS:
        n_int = n_steps = n_contact = 0
        ineff_rates, df_means, exceed = [], [], []
        for ep in EXPECTED_EPS:
            r = data[(s, arm)][ep]
            n_int += r["n_intervened"]; n_steps += r["n_steps"]; n_contact += r["contact_steps"]
            exceed.append(r["exceed_steps"])
            if r["n_intervened"] > 0:
                ineff_rates.append(r["int_ineffective_rate"])
                df_means.append(r["int_df_mean"])
        per_seed[f"s{s}"] = {
            "n_intervened": n_int,
            "intervention_rate_all": n_int / max(n_steps, 1),
            "intervention_rate_contact": n_int / max(n_contact, 1),
            "eps_with_intervention": len(ineff_rates),
            "int_ineffective_rate_mean_over_eps": (float(np.mean(ineff_rates)) if ineff_rates else None),
            "int_df_mean_over_eps": (float(np.mean(df_means)) if df_means else None),
            "exceed_steps_total": int(sum(exceed)),
            "exceed_rate_all": float(np.mean(exceed) / 400),
            "exceed_eps_nonzero": int(sum(1 for x in exceed if x > 0))}
    agg = {"n_intervened": sum(per_seed[f"s{s}"]["n_intervened"] for s in SEEDS)}
    n_steps_all = sum(data[(s, arm)][ep]["n_steps"] for s in SEEDS for ep in EXPECTED_EPS)
    n_contact_all = sum(data[(s, arm)][ep]["contact_steps"] for s in SEEDS for ep in EXPECTED_EPS)
    ineff_all, df_all = [], []
    for s in SEEDS:
        for ep in EXPECTED_EPS:
            r = data[(s, arm)][ep]
            if r["n_intervened"] > 0:
                ineff_all.append(r["int_ineffective_rate"]); df_all.append(r["int_df_mean"])
    agg.update({
        "intervention_rate_all": agg["n_intervened"] / max(n_steps_all, 1),
        "intervention_rate_contact": agg["n_intervened"] / max(n_contact_all, 1),
        "eps_with_intervention": len(ineff_all),
        "int_ineffective_rate_mean_over_eps": float(np.mean(ineff_all)) if ineff_all else None,
        "int_df_mean_over_eps": float(np.mean(df_all)) if df_all else None,
        "exceed_steps_total": sum(per_seed[f"s{s}"]["exceed_steps_total"] for s in SEEDS)})
    results["intervention_stats"][arm] = {"per_seed": per_seed, "all5": agg,
        "note": "干预步 Δf 是步内机械效应，不能聚合为 episode 级安全宣称；"
                "contact_steps 不得单独解释为更安全。"}

# ge_flag 全臂单列（独立失效模式）
for arm in ARMS:
    results["ge_flag_by_arm"][arm] = {f"s{s}": int(sum(data[(s, arm)][ep]["ge_flag"]
        for ep in EXPECTED_EPS)) for s in SEEDS}

with open(os.path.join(OUTDIR, "grid_a_results.json"), "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# ============ 控制台摘要 ============
print("== 配对完整性 ==", "PASS" if pairing["complete"] and not load_errors else "FAIL",
      f"| files={pairing['n_files']} eps={pairing['n_episodes_total']} errors={len(load_errors)} "
      f"hash_mismatch={len(pairing['hash_mismatch'])}")
print("== baseline sanity ==")
for s in SEEDS:
    e = baseline_sanity["per_seed"][f"s{s}"]
    print(f"  s{s}: 100eps={e['success_mean_100']:.2f} (expect≈{e['calibration_expected']})",
          f"subset50={e.get('success_mean_calib_subset50')}",
          "CALIB_OUT_OF_RANGE" if s == 5 else "")
for arm in MAIN_ARMS:
    blk = results["main_comparisons"][arm]
    print(f"== 主比较 {arm} vs baseline ==")
    for ep_name in ["success", "oe_fti"]:
        for setname in ["all5", "seeds1_4"]:
            p = blk["endpoints"][ep_name][setname]["pooled"]
            print(f"  Δ{ep_name} [{setname} pooled] point={p['point']:.4f} CI=[{p['ci_lo']:.4f},{p['ci_hi']:.4f}] n={p['n_pairs']}")
        for s in SEEDS:
            p = blk["endpoints"][ep_name]["all5"]["per_seed"][f"s{s}"]
            print(f"    s{s}: point={p['point']:.4f} CI=[{p['ci_lo']:.4f},{p['ci_hi']:.4f}]")
    ni = blk["noninferiority_all5"]
    print(f"  非劣判定(all5): {'PASS' if ni['pass'] else 'FAIL'} (ci_lo={ni['ci_lo']:.4f} vs margin {NI_MARGIN}) | 异质 seeds={blk['heterogeneous_seeds']}")
print("== 干预速览 (all5) ==")
for arm in FILTER_ARMS:
    a = results["intervention_stats"][arm]["all5"]
    ir = a["int_ineffective_rate_mean_over_eps"]
    print(f"  {arm}: n_int={a['n_intervened']} rate_all={a['intervention_rate_all']:.4f} "
          f"rate_contact={a['intervention_rate_contact']:.4f} exceed={a['exceed_steps_total']} "
          f"ineff={f'{ir:.3f}' if ir is not None else 'NA'}")
print("WROTE grid_a_results.json")

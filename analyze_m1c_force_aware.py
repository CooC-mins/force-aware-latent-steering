#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""analyze_m1c_force_aware.py — M1c force-aware Oracle 离线分析（执行书任务 A2，无新 rollout）。

只读取现有 36,096 tries（oracle/tries_*.jsonl）与 Phase-0 episodes（phase0/episodes_s*_*.jsonl）。
产出 m1c_force_aware_analysis/：definitions.json（先于结果冻结）→ stats.json → report.md + 图。

分类定义（definitions.json，先于任何分类结果生成）：
  参考成功分布 = Phase-0 (+10mm) 各臂 success=True episode 的 oe_fti / oe_ms_peak 分布。
  对一个恢复的 try（success=True）：
    A.「任务成功且力指标处于参考成功分布内」：oe_fti ≤ p95(ref_baseline_succ) 且
       oe_ms_peak ≤ p95(ref_baseline_succ)（两个条件同时满足；参考臂=baseline 成功局）。
    B.「任务成功但高 FTI/peak」：success=True 且不满足 A。
    C.「未恢复」：success=False。
  +15mm 条件的恢复 try 使用同一 +10mm 参考分布（Phase-0 只有 +10mm），在报告中明示此限制。

分析纪律（执行书 §A2）：
  - post hoc 次要分析：不改变 M1c PASS，不生成新的 M2 放行门，不据此扩样。
  - adm15 失败局可能因缺少接触而 FTI 偏低；禁止把「FTI ≤ 失败局」当成唯一安全门。
  - 成功状态匹配对照分臂报告（baseline/stop21/adm15），不把不同接触暴露的解释混为因果。
  - 阈值扫描全部公开，不事后挑选最佳阈值。
"""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(BASE, "m1_gate_2026-12-07", "oracle")
PHASE0 = os.path.join(BASE, "m1_gate_2026-12-07", "phase0")
OUT = os.path.join(BASE, "m1c_force_aware_analysis")
OFFSETS = ["10mm", "15mm"]
RADII = ["0.25", "1.0", "2.0", "full_gaussian"]
KS = [1, 4, 8, 16, 32]
ARMS_P0 = ["baseline", "stop21", "adm15"]
SEEDS = [1, 2, 3, 4, 5]

os.makedirs(OUT, exist_ok=True)


def load_oracle():
    data = {}
    for o in OFFSETS:
        data[o] = {}
        for r in RADII:
            fp = os.path.join(ORACLE, f"tries_{o}_{r.replace('.', 'p')}.jsonl")
            seen, recs = set(), []
            for line in open(fp):
                d = json.loads(line)
                k = (d["policy_seed"], d["ep_seed"], d["try_idx"])
                if k not in seen:
                    seen.add(k)
                    recs.append(d)
            data[o][r] = recs
    return data


def load_phase0():
    eps = {}
    for s in SEEDS:
        for arm in ARMS_P0:
            fp = os.path.join(PHASE0, f"episodes_s{s}_{arm}.jsonl")
            for line in open(fp):
                d = json.loads(line)
                eps[(d["policy_seed"], d["ep_seed"], arm)] = d
    return eps


def dist_stats(vals):
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p95": float(np.percentile(a, 95))}


def main():
    data = load_oracle()
    p0 = load_phase0()

    # ---- Step 0: 冻结定义（先于一切分类结果） ----
    ref = {}
    for arm in ARMS_P0:
        succ = [e for e in p0.values() if e["arm"] == arm and e["success"]]
        ref[arm] = {
            "n": len(succ),
            "oe_fti": dist_stats([e["oe_fti"] for e in succ]),
            "oe_ms_peak": dist_stats([e["oe_ms_peak"] for e in succ]),
        }
    REF_ARM = "baseline"
    ref_fti_p95 = ref[REF_ARM]["oe_fti"]["p95"]
    ref_peak_p95 = ref[REF_ARM]["oe_ms_peak"]["p95"]
    definitions = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frozen_before_results": True,
        "reference": f"Phase-0 +10mm {REF_ARM} success=True episodes 的 oe_fti/oe_ms_peak 分布",
        "ref_fti_p95": ref_fti_p95,
        "ref_peak_p95": ref_peak_p95,
        "classes": {
            "A_within_ref": f"success=True 且 oe_fti <= {ref_fti_p95:.4f} 且 oe_ms_peak <= {ref_peak_p95:.4f}（两条件同时）",
            "B_high_force": "success=True 且不满足 A",
            "C_not_recovered": "success=False",
        },
        "offset15_note": "+15mm 恢复 try 复用同一 +10mm 参考分布（Phase-0 无 +15mm），仅作描述性参照",
        "discipline": "post hoc 次要分析；不改变 M1c PASS；不生成 M2 放行门；不扩样；"
                      "禁止把「FTI≤失败局」当唯一安全门；分臂报告不混因果",
    }
    with open(os.path.join(OUT, "definitions.json"), "w") as f:
        json.dump(definitions, f, ensure_ascii=False, indent=2)

    # ---- 1) 按 offset/radius/K 恢复成功 tries 力分布 ----
    dist_by_k = {}
    for o in OFFSETS:
        dist_by_k[o] = {}
        for r in RADII:
            by_seed = {}
            for d in data[o][r]:
                by_seed.setdefault((d["policy_seed"], d["ep_seed"]), []).append(d)
            for v in by_seed.values():
                v.sort(key=lambda x: x["try_idx"])
            dist_by_k[o][r] = {}
            for K in KS:
                succ_fti, succ_peak = [], []
                for lst in by_seed.values():
                    for d in lst[:K]:
                        if d["success"]:
                            succ_fti.append(d["oe_fti"])
                            succ_peak.append(d["oe_ms_peak"])
                dist_by_k[o][r][K] = {"oe_fti": dist_stats(succ_fti), "oe_ms_peak": dist_stats(succ_peak)}

    # ---- 2) 同一困难种子的 adm15 失败局对照 ----
    hard_keys = {(d["policy_seed"], d["ep_seed"]) for o in OFFSETS for r in RADII for d in data[o][r]}
    fail_eps = [p0[k + ("adm15",)] for k in hard_keys if k + ("adm15",) in p0]
    fail_cmp = {
        "n": len(fail_eps),
        "oe_fti": dist_stats([e["oe_fti"] for e in fail_eps]),
        "oe_ms_peak": dist_stats([e["oe_ms_peak"] for e in fail_eps]),
        "oe_contact_steps": dist_stats([e["oe_contact_steps"] for e in fail_eps]),
    }

    # ---- 5) 三分类（按 definitions.json 冻结定义） ----
    classes = {}
    for o in OFFSETS:
        classes[o] = {}
        for r in RADII:
            nA = nB = nC = 0
            for d in data[o][r]:
                if not d["success"]:
                    nC += 1
                elif d["oe_fti"] <= ref_fti_p95 and d["oe_ms_peak"] <= ref_peak_p95:
                    nA += 1
                else:
                    nB += 1
            classes[o][r] = {"A_within_ref": nA, "B_high_force": nB, "C_not_recovered": nC,
                             "total": nA + nB + nC,
                             "A_frac_of_success": nA / max(nA + nB, 1)}

    # ---- 4) 图：分布 + Pareto + 阈值敏感性（全阈值公开） ----
    # 4a 成功 tries 力分布直方图（+10mm，按半径）vs 参考成功分布
    for metric, ref_p95, xlabel in [("oe_fti", ref_fti_p95, "oe_fti (N·s)"),
                                    ("oe_ms_peak", ref_peak_p95, "oe_ms_peak (N)")]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ref_vals = [e[metric] for e in p0.values() if e["arm"] == REF_ARM and e["success"]]
        ax.hist(ref_vals, bins=50, density=True, alpha=0.45, label=f"phase0 {REF_ARM} succ (ref)", color="gray")
        for r in RADII:
            vals = [d[metric] for d in data["10mm"][r] if d["success"]]
            ax.hist(vals, bins=50, density=True, histtype="step", lw=1.5, label=f"oracle r={r} succ")
        ax.axvline(ref_p95, color="k", ls="--", lw=1, label=f"ref p95={ref_p95:.1f}")
        ax.set_xlabel(xlabel); ax.set_ylabel("density")
        ax.set_title(f"+10mm {metric} dist of successful tries (oracle recovered vs phase0 ref)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"dist_{metric}_10mm.png"), dpi=150)
        plt.close(fig)

    # 4b Pareto：每半径 (mean oe_fti | succ, 恢复率@32) 与 (mean oe_ms_peak | succ, 恢复率@32)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric in zip(axes, ["oe_fti", "oe_ms_peak"]):
        for o, mk in zip(OFFSETS, ["o", "s"]):
            xs, ys, lbls = [], [], []
            for r in RADII:
                by_seed = {}
                for d in data[o][r]:
                    by_seed.setdefault((d["policy_seed"], d["ep_seed"]), []).append(d)
                rec32 = np.mean([any(x["success"] for x in v) for v in by_seed.values()])
                mvals = [d[metric] for d in data[o][r] if d["success"]]
                xs.append(float(np.mean(mvals))); ys.append(float(rec32)); lbls.append(r)
            ax.scatter(xs, ys, marker=mk, label=f"+{o}")
            for x, y, lb in zip(xs, ys, lbls):
                ax.annotate(lb, (x, y), fontsize=7, textcoords="offset points", xytext=(4, 4))
        ax.set_xlabel(f"mean {metric} | success"); ax.set_ylabel("recovery@32")
        ax.set_title(f"recovery@32 vs mean {metric} | success (per radius)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pareto_recovery_force.png"), dpi=150)
    plt.close(fig)

    # 4c 阈值敏感性：A 类占比 vs fti 阈值扫描 / peak 阈值扫描（全网格公开，不挑最优）
    grid = {}
    fti_grid = np.linspace(np.percentile([e["oe_fti"] for e in p0.values() if e["arm"] == REF_ARM and e["success"]], 50),
                           np.percentile([e["oe_fti"] for e in p0.values() if e["arm"] == REF_ARM and e["success"]], 99), 25)
    peak_grid = np.linspace(np.percentile([e["oe_ms_peak"] for e in p0.values() if e["arm"] == REF_ARM and e["success"]], 50),
                            np.percentile([e["oe_ms_peak"] for e in p0.values() if e["arm"] == REF_ARM and e["success"]], 99), 25)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, tg, ref99 in [(axes[0], "oe_fti", fti_grid, ref_fti_p95),
                                  (axes[1], "oe_ms_peak", peak_grid, ref_peak_p95)]:
        for r in RADII:
            succ = [d for d in data["10mm"][r] if d["success"]]
            frac = [float(np.mean([d[metric] <= t for d in succ])) if succ else np.nan for t in tg]
            ax.plot(tg, frac, label=f"r={r}")
        ax.axvline(ref99, color="k", ls="--", lw=1, label="ref p95 (frozen)")
        ax.set_xlabel(f"{metric} threshold"); ax.set_ylabel("frac of successful tries <= threshold")
        ax.set_title(f"+10mm threshold sensitivity (full grid published)")
        ax.legend(fontsize=8)
        grid[metric] = {"grid": [float(x) for x in tg]}
        for i, r in enumerate(RADII):
            succ = [d for d in data["10mm"][r] if d["success"]]
            grid[metric][r] = [float(np.mean([d[metric] <= t for d in succ])) if succ else None for t in tg]
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "threshold_sensitivity.png"), dpi=150)
    plt.close(fig)

    # ---- 汇总 JSON ----
    stats = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "definitions": definitions,
        "phase0_ref_success_dist": ref,
        "oracle_succ_dist_by_offset_radius_K": dist_by_k,
        "adm15_failure_episodes_same_seeds": fail_cmp,
        "classification": classes,
        "threshold_sensitivity_full_grid": grid,
    }
    with open(os.path.join(OUT, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # ---- report.md ----
    L = []
    L.append("# M1c force-aware Oracle 离线分析（任务 A2，post hoc 次要分析）\n")
    L.append("> 生成：`analyze_m1c_force_aware.py`（脚本生成）。数据：oracle 36,096 tries + Phase-0 3,500 episodes；**无新增 rollout**。")
    L.append("> 纪律：本分析**不改变 M1c PASS**、**不生成新的 M2 放行门**、**不据此扩样**；分类与阈值定义先于结果冻结（`definitions.json`）。\n")
    L.append("## 0. 分类定义（先于结果冻结）\n")
    L.append(f"- 参考成功分布：Phase-0 +10mm `{REF_ARM}` 成功 episode（n={ref[REF_ARM]['n']}）："
             f"oe_fti p95 = {ref_fti_p95:.3f} N·s，oe_ms_peak p95 = {ref_peak_p95:.3f} N。")
    L.append("- **A 类**（任务成功且力指标处于参考成功分布内）：success 且 oe_fti ≤ p95 且 oe_ms_peak ≤ p95（两条件同时）。")
    L.append("- **B 类**（任务成功但高 FTI/peak）：success 且不满足 A。")
    L.append("- **C 类**（未恢复）：success=False。")
    L.append("- +15mm 恢复 try 复用同一 +10mm 参考分布（Phase-0 无 +15mm），仅作描述性参照。\n")
    L.append("## 1. 恢复成功 tries 的力分布（按 offset/radius/K）\n")
    for o in OFFSETS:
        L.append(f"### +{o}\n")
        L.append("| 半径 | K | n(succ tries ≤K) | oe_fti mean±SD | p50/p90/p95 | oe_ms_peak mean±SD | p50/p90/p95 |")
        L.append("|---|---|---|---|---|---|---|")
        for r in RADII:
            for K in KS:
                f = dist_by_k[o][r][K]["oe_fti"]; p = dist_by_k[o][r][K]["oe_ms_peak"]
                if f["n"] == 0:
                    continue
                L.append(f"| {r} | {K} | {f['n']} | {f['mean']:.2f}±{f['sd']:.2f} | "
                         f"{f['p50']:.1f}/{f['p90']:.1f}/{f['p95']:.1f} | {p['mean']:.2f}±{p['sd']:.2f} | "
                         f"{p['p50']:.1f}/{p['p90']:.1f}/{p['p95']:.1f} |")
        L.append("")
    L.append("## 2. 与同一困难种子 adm15 失败局的描述性对照\n")
    L.append(f"- adm15 失败局（同一 141 困难种子，n={fail_cmp['n']}）："
             f"oe_fti mean {fail_cmp['oe_fti']['mean']:.2f}（p50 {fail_cmp['oe_fti']['p50']:.1f}），"
             f"oe_ms_peak mean {fail_cmp['oe_ms_peak']['mean']:.2f}，"
             f"oe_contact_steps mean {fail_cmp['oe_contact_steps']['mean']:.0f}。")
    L.append("- **注意**：失败局常因未完成插入、接触时间更短而 FTI 偏低；"
             "**禁止把「FTI ≤ 失败局」当成唯一安全门**——恢复局接触暴露更长，FTI 更高不必然更危险，需结合 peak 与成功状态匹配对照（§3）解读。\n")
    L.append("## 3. 与 Phase-0 成功 episode 的成功状态匹配对照（分臂）\n")
    L.append("| 参考臂（成功局） | n | oe_fti mean±SD | p50/p90/p95 | oe_ms_peak mean±SD | p50/p90/p95 |")
    L.append("|---|---|---|---|---|---|")
    for arm in ARMS_P0:
        f = ref[arm]["oe_fti"]; p = ref[arm]["oe_ms_peak"]
        L.append(f"| {arm} succ | {ref[arm]['n']} | {f['mean']:.2f}±{f['sd']:.2f} | "
                 f"{f['p50']:.1f}/{f['p90']:.1f}/{f['p95']:.1f} | {p['mean']:.2f}±{p['sd']:.2f} | "
                 f"{p['p50']:.1f}/{p['p90']:.1f}/{p['p95']:.1f} |")
    L.append("")
    L.append("- 三臂成功局的接触暴露不同（干预策略不同），此处为**成功状态匹配的描述性对照**，不把不同接触暴露的解释混为因果。\n")
    L.append("## 4. 三分类结果（冻结定义）\n")
    L.append("| offset | 半径 | A（成功且力在参考分布内） | B（成功但高 FTI/peak） | C（未恢复） | A/(A+B) |")
    L.append("|---|---|---|---|---|---|")
    for o in OFFSETS:
        for r in RADII:
            c = classes[o][r]
            L.append(f"| +{o} | {r} | {c['A_within_ref']} | {c['B_high_force']} | {c['C_not_recovered']} | {c['A_frac_of_success']:.3f} |")
    L.append("")
    L.append("## 5. 图与阈值敏感性\n")
    L.append("- `dist_oe_fti_10mm.png` / `dist_oe_ms_peak_10mm.png`：恢复成功样本 vs Phase-0 参考成功分布。")
    L.append("- `pareto_recovery_force.png`：逐半径 恢复率@32—力均值 Pareto（+10mm/+15mm）。")
    L.append("- `threshold_sensitivity.png` + `stats.json.threshold_sensitivity_full_grid`：A 类占比对 FTI/peak 阈值的**全网格**敏感性（25 点，全公开，不挑最优阈值）；冻结阈值（ref p95）以虚线标出。\n")
    L.append("## 6. 结论边界\n")
    L.append("- 本分析为 post hoc 次要分析；M1c PASS 判定不受影响；不构成 M2 放行门或扩样依据。")
    L.append("- A/B/C 分类只描述恢复候选的力指标相对参考成功分布的位置，不构成「力安全成功可达」的证明（无独立力安全判据）。")
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"[Saved] {OUT}/report.md, stats.json, definitions.json, 4 png")


if __name__ == "__main__":
    main()

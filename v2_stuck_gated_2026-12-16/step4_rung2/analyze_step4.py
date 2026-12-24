#!/usr/bin/env python3
"""Step 4 五臂对比分析（v2，2026-12-23；口径与 analyze_step3.py 一致）。

- 既有四臂：step3_rung1/step3_{baseline,adm15,rung1,spiral}.jsonl（79500-79599，冻结）；
- 新增 rung2 臂：step4_rung2/step4_rung2.jsonl（同段、同 SALT、同 ps 轮转，逐位配对）；
- 统计：ep_seed 配对 bootstrap B=10000（boot_seed=20261223），不冒用 run 级 CI；
- 门预演（正式裁决留 81000-81199 封箱段，执行书 §2.4 修订版）：
    G1: succ(rung2) >= max(baseline+0.02, adm15+0.05) 且 easy 保留 >= 0.92（CI 下界口径）
    G2: hard 恢复率 >= 0.25
    G3: 相对 baseline 的 Δoe_fti / Δoe_ms_peak 配对 95% CI 上限 < 0（预演：100 局功效声明）
"""
import argparse
import json
import os

import numpy as np

STEP3 = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step3_rung1"
STEP4 = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step4_rung2"
ARMS3 = ["baseline", "adm15", "rung1", "spiral"]
B = 10000
BOOT_SEED = 20261223


def load(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        r = json.loads(line)
        out[r["ep_seed"]] = r
    return out


def boot_ci(deltas, rng):
    deltas = np.asarray(deltas, dtype=float)
    n = len(deltas)
    if n == 0:
        return (float("nan"),) * 3
    idx = rng.integers(0, n, size=(B, n))
    means = deltas[idx].mean(axis=1)
    return float(deltas.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - s) / d, (c + s) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step4-dir", default=STEP4,
                    help="rung2 评测 jsonl 所在目录（默认原 step4_rung2 目录）")
    ap.add_argument("--tag", default="",
                    help="臂后缀：读取 step4_rung2{tag}.jsonl，输出 step4_analysis{tag}.json")
    args = ap.parse_args()

    data = {a: load(os.path.join(STEP3, f"step3_{a}.jsonl")) for a in ARMS3}
    data["rung2"] = load(os.path.join(args.step4_dir, f"step4_rung2{args.tag}.jsonl"))
    ARMS = ARMS3 + ["rung2"]
    common = set.intersection(*[set(d) for d in data.values() if d])
    print(f"per-arm n: {{{', '.join(f'{a}:{len(data[a])}' for a in ARMS)}}}; paired common: {len(common)}")
    if not common or len(data["rung2"]) == 0:
        print("rung2 data incomplete; rerun after eval_step4 finishes")
        return
    seeds = sorted(common)
    succ = {a: np.array([data[a][s]["outcome"] == "success" for s in seeds], dtype=float)
            for a in ARMS}
    rng = np.random.default_rng(BOOT_SEED)

    rep = {"n_paired": len(seeds), "B": B, "boot_seed": BOOT_SEED, "arms": {}}
    print("\n== 成功率 ==")
    for a in ARMS:
        k = int(succ[a].sum())
        rep["arms"][a] = {"succ": k, "rate": round(k / len(seeds), 4)}
        print(f"  {a:9s}: {k}/{len(seeds)} = {k/len(seeds):.3f}")

    print("\n== 配对 Δsucc（rung2 减各臂） ==")
    rep["rung2_minus"] = {}
    for b in ["adm15", "baseline", "rung1", "spiral"]:
        m, lo, hi = boot_ci(succ["rung2"] - succ[b], rng)
        rep["rung2_minus"][b] = dict(d=round(m, 4), ci=[round(lo, 4), round(hi, 4)])
        print(f"  rung2 - {b:9s}: {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    easy = np.array([data["baseline"][s]["outcome"] == "success" for s in seeds])
    hard = ~easy
    rep["easy_hard"] = {"n_easy": int(easy.sum()), "n_hard": int(hard.sum())}
    print(f"\n== easy({easy.sum()}) / hard({hard.sum()}) ==")
    rep["easy_retention"] = {}
    for a in ["adm15", "rung1", "spiral", "rung2"]:
        k = float(succ[a][easy].sum())
        p, lo, hi = wilson(int(k), int(easy.sum()))
        gate = "PASS" if lo >= 0.92 else ("FAIL" if hi < 0.92 else "INDETERMINATE")
        rep["easy_retention"][a] = dict(rate=round(p, 4), ci=[round(lo, 4), round(hi, 4)],
                                        gate_ci_lower_ge_092=gate)
        print(f"  easy 保留率 {a:9s}: {p:.3f} [{lo:.3f},{hi:.3f}]  门(CI下界>=0.92): {gate}")
    rep["hard_recovery"] = {}
    for a in ARMS:
        r = float(succ[a][hard].mean())
        rep["hard_recovery"][a] = round(r, 4)
        print(f"  hard 恢复率 {a:9s}: {r:.3f}")
    m, lo, hi = boot_ci(succ["rung2"][hard] - succ["adm15"][hard], rng)
    rep["hard_delta_rung2_vs_adm15"] = dict(d=round(m, 4), ci=[round(lo, 4), round(hi, 4)])
    print(f"  hard: rung2 - adm15 = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n== 门预演（正式裁决留封箱段） ==")
    r2 = float(succ["rung2"].mean())
    g1_thresh = max(float(succ["baseline"].mean()) + 0.02, float(succ["adm15"].mean()) + 0.05)
    rep["gates_preview"] = {
        "G1_succ": {"value": round(r2, 4), "thresh": round(g1_thresh, 4),
                    "pass_point_est": bool(r2 >= g1_thresh)},
        "G1_easy": rep["easy_retention"]["rung2"]["gate_ci_lower_ge_092"],
        "G2_hard_ge_025": {"value": rep["hard_recovery"]["rung2"],
                           "pass_point_est": bool(rep["hard_recovery"]["rung2"] >= 0.25)},
    }
    print(f"  G1: succ(rung2)={r2:.3f} vs max(base+0.02, adm+0.05)={g1_thresh:.3f} "
          f"-> {'PASS' if r2 >= g1_thresh else 'FAIL'} (点估计)")
    print(f"  G2: hard 恢复 {rep['hard_recovery']['rung2']:.3f} >= 0.25 "
          f"-> {'PASS' if rep['hard_recovery']['rung2'] >= 0.25 else 'FAIL'} (点估计)")

    print("\n== 安全（G3 预演，rung2 vs baseline 配对 CI） ==")
    rep["safety"] = {}
    fti_b = np.array([data["baseline"][s]["oe_fti"] for s in seeds])
    fti_2 = np.array([data["rung2"][s]["oe_fti"] for s in seeds])
    m, lo, hi = boot_ci(fti_2 - fti_b, rng)
    rep["safety"]["d_oe_fti_vs_baseline"] = dict(d=round(m, 4), ci=[round(lo, 4), round(hi, 4)])
    print(f"  Δoe_fti(rung2-baseline) = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  (G3 要求 CI 上限<0)")
    if "oe_ms_peak" in next(iter(data["rung2"].values())):
        ms_b = np.array([data["baseline"][s].get("oe_ms_peak", np.nan) for s in seeds])
        ms_2 = np.array([data["rung2"][s]["oe_ms_peak"] for s in seeds])
        if not np.isnan(ms_b).any():
            m, lo, hi = boot_ci(ms_2 - ms_b, rng)
            rep["safety"]["d_oe_ms_peak_vs_baseline"] = dict(d=round(m, 4),
                                                             ci=[round(lo, 4), round(hi, 4)])
            print(f"  Δoe_ms_peak(rung2-baseline) = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        else:
            print("  baseline 臂缺 oe_ms_peak 字段（step3 未记录）——封箱评估需补采集")
            rep["safety"]["d_oe_ms_peak_vs_baseline"] = "unavailable_step3_missing_field"
    for a in ARMS:
        fti = np.array([data[a][s]["oe_fti"] for s in seeds])
        rep["safety"][a] = {"oe_fti_median": round(float(np.median(fti)), 3),
                            "oe_fti_p90": round(float(np.percentile(fti, 90)), 3)}

    print("\n== rung2 机制 ==")
    latched = [data["rung2"][s] for s in seeds if data["rung2"][s]["latch_chunk"] is not None]
    tiers = {}
    for r in latched:
        tiers[r["latch_tier"]] = tiers.get(r["latch_tier"], 0) + 1
    n_rec = sum(1 for r in latched if r["outcome"] == "success")
    rec_chunks = [r["first_succ_chunk"] - r["latch_chunk"] for r in latched
                  if r["outcome"] == "success" and r["first_succ_chunk"] is not None]
    w = [r["w_norm_mean"] for r in data["rung2"].values()
         if r.get("w_norm_mean") is not None]
    rep["rung2_mech"] = {"n_latched": len(latched), "tiers": tiers,
                         "success_after_latch": n_rec,
                         "recovery_speed_chunks_median": float(np.median(rec_chunks)) if rec_chunks else None,
                         "w_norm_mean_overall": round(float(np.mean(w)), 4) if w else None}
    print(f"  锁存 {len(latched)} tiers={tiers} 锁存后成功 {n_rec}")
    if rec_chunks:
        w_txt = f"{np.mean(w):.3f}" if w else "NA"
        print(f"  恢复速度中位 {np.median(rec_chunks):.0f} chunks；w‖均值 {w_txt}")
    worst = sum(1 for i, s in enumerate(seeds) if easy[i]
                and data["rung2"][s]["latch_chunk"] is not None
                and data["rung2"][s]["outcome"] == "fail")
    rep["worst_quadrant_easy_latched_fail"] = worst
    print(f"  最差象限(easy∩锁存∩fail): {worst}")

    path = os.path.join(args.step4_dir, f"step4_analysis{args.tag}.json")
    with open(path, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("\n->", path)


if __name__ == "__main__":
    main()

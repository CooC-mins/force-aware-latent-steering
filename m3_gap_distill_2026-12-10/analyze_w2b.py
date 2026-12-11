#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_w2b.py — M3 W2b 行为门判定（预注册 §3，点估计，CI 不改判）。

输入（eval seeds 80600–80699，+10mm，policy_seed=1，salt=m1_phase0_v1）：
  w2/episodes_distilled_ps1.jsonl      主模型
  w2/episodes_distilled_all141.jsonl   次模型（探索，不支撑终点）
  w2/episodes_steer_comply.jsonl       SC(ps1,seed7101) 同块（eval_m2_pilot.py）
  w2/episodes_s1_baseline.jsonl        Baseline 同块（run_phase0_gate.py）
门：①succ(D)≥succ(SC)+0.05 ②succ(D)≥succ(B)−0.10
    ③Δoe_peak≤+0.5N 且 Δoe_fti≤+5N·s（paired mean） ④完整性。
"""
import os, json, time
import numpy as np

M3 = "m3_gap_distill_2026-12-10"
W2 = os.path.join(M3, "w2")
SEEDS = list(range(80600, 80700))
BOOT = 10000
RNG = np.random.default_rng(20261210)


def load(path):
    recs = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            recs[r["ep_seed"]] = r
    return recs


def boot_ci(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    idx = RNG.integers(0, n, size=(BOOT, n))
    ms = d[idx].mean(axis=1)
    return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]


def main():
    D = load(os.path.join(W2, "episodes_distilled_ps1.jsonl"))
    S = load(os.path.join(W2, "episodes_steer_comply.jsonl"))
    B = load(os.path.join(W2, "episodes_s1_baseline.jsonl"))
    A = load(os.path.join(W2, "episodes_distilled_all141.jsonl"))
    integ = True
    for name, recs in [("distilled_ps1", D), ("steer_comply", S), ("baseline", B),
                       ("distilled_all141", A)]:
        if sorted(recs.keys()) != SEEDS:
            integ = False
            print(f"[integrity FAIL] {name}: coverage {len(recs)}")
    succ = lambda R: np.array([float(R[s]["success"]) for s in SEEDS])
    fti = lambda R: np.array([R[s]["oe_fti"] for s in SEEDS])
    peak = lambda R: np.array([R[s]["oe_ms_peak"] for s in SEEDS])

    ds, sb, db = succ(D), succ(S), succ(B)
    d_fti = fti(D) - fti(B)
    d_peak = peak(D) - peak(B)
    raw = {n: {"succ": round(float(succ(R).mean()), 4),
               "oe_fti": round(float(fti(R).mean()), 3),
               "oe_peak": round(float(peak(R).mean()), 3)}
           for n, R in [("distilled_ps1", D), ("steer_comply", S), ("baseline", B),
                        ("distilled_all141", A)]}
    # Am#5：成功率门用整数计数精确比较（Δ=n_D−n_SC vs 5 个 episode），
    # 避免 (22/100)−(17/100) 的 float64 舍入（0.0499…<0.05）伪影；点估计语义不变。
    nD, nS, nB = int(ds.sum()), int(sb.sum()), int(db.sum())
    g1 = (nD - nS) >= 5          # ≥ +0.05 × 100 seeds
    g2 = nD >= nB - 10           # ≥ baseline − 0.10 × 100 seeds
    g3 = float(d_peak.mean()) <= 0.5 and float(d_fti.mean()) <= 5.0
    gates = {"g1_succ_d_minus_sc>=+0.05": bool(g1),
             "g2_succ_d>=baseline-0.10": bool(g2),
             "g3_oe_not_worse": bool(g3),
             "g4_integrity": bool(integ)}
    verdict = "pass" if (g1 and g2 and g3 and integ) else \
              ("engineering_invalid" if not integ else "fail")
    paired = {
        "counts": {"n_distilled_ps1": nD, "n_sc": nS, "n_baseline": nB},
        "d_succ_minus_sc": {"mean": round(float(ds.mean() - sb.mean()), 4),
                            "ci": boot_ci(ds - sb)},
        "d_succ_minus_base": {"mean": round(float(ds.mean() - db.mean()), 4),
                              "ci": boot_ci(ds - db)},
        "d_oe_fti_minus_base": {"mean": round(float(d_fti.mean()), 4), "ci": boot_ci(d_fti)},
        "d_oe_peak_minus_base": {"mean": round(float(d_peak.mean()), 4), "ci": boot_ci(d_peak)},
    }
    rep = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "eval_seeds": [80600, 80699], "offset": "+10mm", "protocol": {
               "policy_seed": 1, "salt": "m1_phase0_v1", "chunks": 100, "act": 4},
           "raw": raw, "paired": paired, "gates": gates, "verdict": verdict,
           "note": "点估计判定，CI 不改判；all141 为探索性，不支撑终点。"}
    out = os.path.join(W2, "w2b_gate_report.json")
    json.dump(rep, open(out, "w"), indent=2, ensure_ascii=False)
    for n, v in raw.items():
        print(f"{n:18s} succ={v['succ']:.3f} oe_fti={v['oe_fti']:.1f} oe_peak={v['oe_peak']:.2f}")
    for k, v in gates.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    print(f"VERDICT: {verdict} -> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analyze_phase0_gates.py — corrected+synchronized Phase-0 Gate-M1a/M1b 判定脚本。

Gate-M1a（身份/同步层）：
  对 adm 臂中 I=0（整局未干预）的 episode，与同 (policy_seed, eval_ep_seed) 的
  baseline episode 比较 act_hash 与 obs_hash 是否逐位一致。
  预注册硬条件：n01=n10=0（两类不一致计数均为 0）→ PASS。

Gate-M1b（效果层）：
  1) adm15 vs baseline 的 Δoe_ms_peak 配对 bootstrap CI（B=2000, rng=20261207,
     Δ=method−baseline）上限 < 0；
  2) adm15 的 success 高于 stop21（点估计比较）。
  两项均满足 → PASS。

输入：m1_gate_2026-12-07/phase0/episodes_s{1..5}_{arm}.jsonl
输出：m1_gate_2026-12-07/phase0/gates_m1ab.json + 终端打印。
"""
import json, os, sys, hashlib
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "m1_gate_2026-12-07", "phase0")
ARMS = ["baseline", "stop21", "damp21", "stop10", "adm10", "adm15", "adm21"]
SEEDS = [1, 2, 3, 4, 5]
B = 2000
RNG_SEED = 20261207


def load_episodes():
    eps = []
    for s in SEEDS:
        for arm in ARMS:
            fp = os.path.join(OUT, f"episodes_s{s}_{arm}.jsonl")
            if not os.path.exists(fp):
                continue
            with open(fp) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        eps.append(json.loads(line))
    return eps


def paired_bootstrap(base_vals, meth_vals, rng):
    """配对 Δ=method−baseline bootstrap CI (B=2000)。返回 (delta, lo, hi)。"""
    a = np.asarray(base_vals, dtype=float)
    b = np.asarray(meth_vals, dtype=float)
    assert len(a) == len(b) and len(a) > 0
    d = b - a
    n = len(d)
    means = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        means[i] = d[idx].mean()
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    eps = load_episodes()
    result = {"n_episodes_loaded": len(eps)}
    by_key = {}
    for e in eps:
        by_key[(e["policy_seed"], e["ep_seed"], e["arm"])] = e

    # ---------- Gate-M1a ----------
    m1a = {"checks": []}
    n01 = n10 = 0
    i0_total = 0
    for (ps, es, arm), e in list(by_key.items()):
        if not arm.startswith("adm"):
            continue
        if e.get("intervention_episode", True):  # I=0 = 整局未干预
            continue
        i0_total += 1
        base = by_key.get((ps, es, "baseline"))
        if base is None:
            n10 += 1
            m1a["checks"].append({"pair": [ps, es, arm], "issue": "missing_baseline"})
            continue
        if base.get("act_hash") != e.get("act_hash"):
            n01 += 1
            m1a["checks"].append({"pair": [ps, es, arm], "issue": "act_hash_mismatch"})
        if base.get("obs_hash") != e.get("obs_hash"):
            n01 += 1
            m1a["checks"].append({"pair": [ps, es, arm], "issue": "obs_hash_mismatch"})
    m1a.update({"i0_episodes": i0_total, "n01": n01, "n10": n10,
                "pass": bool(i0_total > 0 and n01 == 0 and n10 == 0)})
    result["gate_m1a"] = m1a

    # ---------- Gate-M1b ----------
    rng = np.random.default_rng(RNG_SEED)
    m1b = {}
    pairs = [(ps, es) for (ps, es, arm) in by_key if arm == "baseline"]
    pairs.sort()

    def metric(ep, k):
        return ep.get(k, np.nan)

    for k in ["oe_ms_peak", "oe_fti", "oe_sum_peak"]:
        bv = [metric(by_key[p + ("baseline",)], k) for p in pairs]
        mv = [metric(by_key.get(p + ("adm15",), {}), k) for p in pairs]
        ok = [i for i in range(len(pairs)) if not (np.isnan(bv[i]) or np.isnan(mv[i]))]
        bv = [bv[i] for i in ok]; mv = [mv[i] for i in ok]
        if len(bv) == 0:
            m1b[f"delta_{k}"] = None
            continue
        d, lo, hi = paired_bootstrap(bv, mv, rng)
        m1b[f"delta_{k}"] = {"delta": d, "ci": [lo, hi], "n_pairs": len(bv)}

    # success：adm15 vs stop21 点估计 + Δsuccess CI（NI 界 −0.05 仅用于 success，预注册）
    def succ_aligned(arm, ref):
        common = [p for p in pairs if p + (arm,) in by_key and p + (ref,) in by_key]
        vals = [by_key[p + (arm,)].get("success", 0) for p in common]
        rvals = [by_key[p + (ref,)].get("success", 0) for p in common]
        return vals, rvals
    s_base, s_adm15, s_stop21 = [], [], []
    for arm in ["baseline", "adm15", "stop21"]:
        v = [by_key[p + (arm,)].get("success", 0) for p in pairs if p + (arm,) in by_key]
        {"baseline": s_base, "adm15": s_adm15, "stop21": s_stop21}[arm].extend(v)
    m1b["success"] = {"baseline": float(np.mean(s_base)) if s_base else None,
                      "adm15": float(np.mean(s_adm15)) if s_adm15 else None,
                      "stop21": float(np.mean(s_stop21)) if s_stop21 else None,
                      "n": {"baseline": len(s_base), "adm15": len(s_adm15), "stop21": len(s_stop21)}}
    va, vb = succ_aligned("adm15", "baseline")
    if va and len(va) == len(vb):
        d, lo, hi = paired_bootstrap(vb, va, rng)
        m1b["delta_success_adm15_vs_baseline"] = {"delta": d, "ci": [lo, hi], "n_pairs": len(vb)}

    dpeak = m1b.get("delta_oe_ms_peak")
    cond1 = bool(dpeak and dpeak["ci"][1] < 0)
    cond2 = bool(m1b["success"]["adm15"] is not None and m1b["success"]["stop21"] is not None
                 and m1b["success"]["adm15"] > m1b["success"]["stop21"])
    m1b["pass"] = bool(cond1 and cond2)
    m1b["conditions"] = {"delta_oe_ms_peak_ci_upper_lt_0": cond1,
                         "success_adm15_gt_stop21": cond2}
    result["gate_m1b"] = m1b

    fp = os.path.join(OUT, "gates_m1ab.json")
    with open(fp, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"\n[Saved] {fp}")
    print(f"Gate-M1a: {'PASS' if m1a['pass'] else 'FAIL'} | Gate-M1b: {'PASS' if m1b['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()

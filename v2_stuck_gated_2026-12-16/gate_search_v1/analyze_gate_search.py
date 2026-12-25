#!/usr/bin/env python3
"""GateSearch v1 验证段配对分析（与冻结 Step3 四臂比较，B=10000, boot_seed=20261223）。"""
import json
import os
import numpy as np

BASE = "/data/coding/dsrl/v2_stuck_gated_2026-12-16"
S3 = f"{BASE}/step3_rung1"
HERE = os.path.dirname(os.path.abspath(__file__))
B = 10000
BOOT_SEED = 20261223


def load(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[r["ep_seed"]] = r
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - s) / d, (c + s) / d


def main():
    data = {a: load(f"{S3}/step3_{a}.jsonl") for a in ["baseline", "adm15", "rung1", "spiral"]}
    g = load(f"{HERE}/dev_gate_search_v1.jsonl")
    data["gate_search_v1"] = g
    common = set.intersection(*[set(d) for d in data.values()])
    if not common:
        raise SystemExit("no common seeds")
    seeds = sorted(common)
    if len(seeds) < 100:
        raise SystemExit(f"incomplete eval: {len(seeds)}/100 common seeds")
    arms = list(data.keys())
    rng = np.random.default_rng(BOOT_SEED)
    succ = {a: np.array([data[a][s]["outcome"] == "success" for s in seeds], dtype=float) for a in arms}

    def boot(deltas):
        idx = rng.integers(0, len(deltas), size=(B, len(deltas)))
        m = deltas[idx].mean(axis=1)
        return [round(float(deltas.mean()), 4), round(float(np.percentile(m, 2.5)), 4),
                round(float(np.percentile(m, 97.5)), 4)]

    easy = succ["baseline"] == 1
    hard = succ["baseline"] == 0
    ne, nh = int(easy.sum()), int(hard.sum())
    sp = succ["gate_search_v1"]

    rep = {"n_paired": len(seeds), "B": B, "boot_seed": BOOT_SEED, "arms": {}}
    for a in arms:
        k = int(succ[a].sum())
        rep["arms"][a] = {"succ": k, "rate": round(k / len(seeds), 4)}
    rep["gate_minus"] = {a: boot(sp - succ[a]) for a in ["adm15", "baseline", "rung1", "spiral"]}

    easy_ret = {}
    for a in ["adm15", "rung1", "gate_search_v1"]:
        k = int((succ[a] == 1)[easy].sum())
        p, lo, hi = wilson(k, ne)
        easy_ret[a] = {"succ": k, "n": ne, "rate": round(p, 4), "ci": [round(lo, 4), round(hi, 4)],
                       "point_ge_092": bool(p >= 0.92),
                       "gate_ci_lower_ge_092": "PASS" if lo >= 0.92 else "INDETERMINATE"}
    rep["easy_retention"] = easy_ret

    hard_rec = {a: round(float((succ[a] == 1)[hard].mean()), 4) for a in ["baseline", "adm15", "rung1", "spiral", "gate_search_v1"]}
    rep["hard_recovery"] = hard_rec
    rep["hard_succ_counts"] = {a: int((succ[a] == 1)[hard].sum()) for a in ["adm15", "rung1", "gate_search_v1"]}

    r2 = float(sp.mean())
    g1_thr = max(float(succ["baseline"].mean()) + 0.02, float(succ["adm15"].mean()) + 0.05)
    rep["gates_preview"] = {
        "G1_succ": {"value": round(r2, 4), "thresh": round(g1_thr, 4), "pass_point_est": bool(r2 >= g1_thr)},
        "G1_easy_point_ge_092": bool(easy_ret["gate_search_v1"]["rate"] >= 0.92),
        "G1_easy_ci_status": easy_ret["gate_search_v1"]["gate_ci_lower_ge_092"],
        "G2_hard_ge_025": {"value": hard_rec["gate_search_v1"], "pass_point_est": bool(hard_rec["gate_search_v1"] >= 0.25)},
    }

    fti_b = np.array([data["baseline"][s]["oe_fti"] for s in seeds])
    fti_g = np.array([data["gate_search_v1"][s]["oe_fti"] for s in seeds])
    fti_ad = np.array([data["adm15"][s]["oe_fti"] for s in seeds])
    ms_b = np.array([data["baseline"][s].get("oe_ms_peak", np.nan) for s in seeds])
    ms_g = np.array([data["gate_search_v1"][s]["oe_ms_peak"] for s in seeds])
    ms_ad = np.array([data["adm15"][s].get("oe_ms_peak", np.nan) for s in seeds])
    rep["safety"] = {
        "d_fti_gate_minus_baseline": boot(fti_g - fti_b),
        "d_fti_gate_minus_adm15": boot(fti_g - fti_ad),
        "fti_median": {a: round(float(np.median([data[a][s]["oe_fti"] for s in seeds])), 3) for a in ["baseline", "adm15", "gate_search_v1"]},
        "fti_p90": {a: round(float(np.percentile([data[a][s]["oe_fti"] for s in seeds], 90)), 3) for a in ["baseline", "adm15", "gate_search_v1"]},
        "d_ms_peak_gate_minus_baseline": boot(ms_g - ms_b) if not np.isnan(ms_b).any() else "baseline_missing_step3",
        "d_ms_peak_gate_minus_adm15": boot(ms_g - ms_ad) if not np.isnan(ms_ad).any() else "adm15_missing_check",
        "ms_peak_median": {"baseline": round(float(np.nanmedian(ms_b)), 3) if not np.all(np.isnan(ms_b)) else None,
                           "gate_search_v1": round(float(np.median(ms_g)), 3)},
    }

    # Mechanism & consistency checks
    flagged = [s for s in seeds if data["gate_search_v1"][s].get("flagged")]
    nonflag = [s for s in seeds if not data["gate_search_v1"][s].get("flagged")]
    n_nonflag_diff = sum(data["gate_search_v1"][s]["outcome"] != data["baseline"][s]["outcome"] for s in nonflag)
    easy_flagged = sum(1 for s in flagged if easy[seeds.index(s)])
    hard_flagged = sum(1 for s in flagged if hard[seeds.index(s)])
    rec = {
        "n_flagged": len(flagged), "easy_flagged_of_73": int(easy_flagged), "hard_flagged_of_27": int(hard_flagged),
        "hard_recall_flagged": round(hard_flagged / max(nh, 1), 4),
        "easy_fpr_flagged": round(easy_flagged / max(ne, 1), 4),
        "nonflagged_count": len(nonflag), "nonflagged_outcome_diff_vs_frozen_baseline": int(n_nonflag_diff),
        "successes_on_flagged": int(sum(data["gate_search_v1"][s]["outcome"] == "success" for s in flagged)),
        "p_fail_mean": round(float(np.mean([data["gate_search_v1"][s]["p_fail"] for s in seeds if data["gate_search_v1"][s]["p_fail"] is not None])), 4),
    }
    rep["mechanism"] = rec

    with open(f"{HERE}/dev_gate_search_v1_analysis.json", "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)

    lines = []
    lines.append(f"n_paired={len(seeds)}")
    for a in arms:
        lines.append(f"  {a:16s}: {rep['arms'][a]['succ']}/100 = {rep['arms'][a]['rate']:.3f}")
    lines.append("配对 Δ（gate_search − 对照）:")
    for a, v in rep["gate_minus"].items():
        lines.append(f"  vs {a:8s}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    lines.append(f"easy: gate={easy_ret['gate_search_v1']['rate']:.3f} {easy_ret['gate_search_v1']['ci']} CI状态={easy_ret['gate_search_v1']['gate_ci_lower_ge_092']} 点估计>=0.92={easy_ret['gate_search_v1']['point_ge_092']}")
    lines.append(f"hard: gate={hard_rec['gate_search_v1']} ({rep['hard_succ_counts']['gate_search_v1']}/27) vs adm15={hard_rec['adm15']} rung1={hard_rec['rung1']}")
    lines.append(f"门预演: {json.dumps(rep['gates_preview'], ensure_ascii=False)}")
    lines.append(f"G3 Δoe_fti: {rep['safety']['d_fti_gate_minus_baseline']} (要求CI上界<0)")
    lines.append(f"机制: {json.dumps(rec, ensure_ascii=False)}")
    summary = "\n".join(lines)
    print(summary, flush=True)
    with open(f"{HERE}/GATE_SEARCH_V1_AUTO_SUMMARY.md", "w") as f:
        f.write(f"# GateSearch v1 验证段自动摘要（{__import__('time').strftime('%Y-%m-%d %H:%M')}）\n\n```\n{summary}\n```\n")
    print("ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()

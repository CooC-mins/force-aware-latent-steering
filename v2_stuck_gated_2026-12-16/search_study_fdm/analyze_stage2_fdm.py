#!/usr/bin/env python3
"""Stage 2 FDM 验证段配对分析（对照冻结 Step3 四臂，B=10000, boot_seed=20261223）。"""
import json
import os
import time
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
    dev_path = f"{HERE}/dev_stage2_fdm.jsonl"
    n_lines = sum(1 for _ in open(dev_path))
    if n_lines != 100:
        raise SystemExit(f"Refuse analyze: dev file has {n_lines} lines, need exactly 100")

    data = {a: load(f"{S3}/step3_{a}.jsonl") for a in ["baseline", "adm15", "rung1", "spiral"]}
    data["stage2_fdm"] = load(dev_path)
    seeds = sorted(set.intersection(*[set(d) for d in data.values()]))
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
    sp = succ["stage2_fdm"]

    rep = {"n_paired": len(seeds), "B": B, "boot_seed": BOOT_SEED, "arms": {}}
    for a in arms:
        k = int(succ[a].sum())
        rep["arms"][a] = {"succ": k, "rate": round(k / len(seeds), 4)}
    rep["stage2_minus"] = {a: boot(sp - succ[a]) for a in ["adm15", "baseline", "rung1", "spiral"]}

    easy_ret = {}
    for a in ["adm15", "rung1", "stage2_fdm"]:
        k = int((succ[a] == 1)[easy].sum())
        p, lo, hi = wilson(k, ne)
        easy_ret[a] = {"succ": k, "n": ne, "rate": round(p, 4), "ci": [round(lo, 4), round(hi, 4)],
                       "point_ge_092": bool(p >= 0.92),
                       "gate_ci_lower_ge_092": "PASS" if lo >= 0.92 else "INDETERMINATE"}
    rep["easy_retention"] = easy_ret
    hard_rec = {a: round(float((succ[a] == 1)[hard].mean()), 4) for a in arms}
    rep["hard_recovery"] = hard_rec
    rep["hard_succ_counts"] = {a: int((succ[a] == 1)[hard].sum()) for a in arms}

    r2 = float(sp.mean())
    g1_thr = max(float(succ["baseline"].mean()) + 0.02, float(succ["adm15"].mean()) + 0.05)
    rep["gates_preview"] = {
        "G1_succ": {"value": round(r2, 4), "thresh": round(g1_thr, 4), "pass_point_est": bool(r2 >= g1_thr)},
        "G1_easy_point_ge_092": bool(easy_ret["stage2_fdm"]["rate"] >= 0.92),
        "G1_easy_ci_status": easy_ret["stage2_fdm"]["gate_ci_lower_ge_092"],
        "G2_hard_ge_025": {"value": hard_rec["stage2_fdm"], "pass_point_est": bool(hard_rec["stage2_fdm"] >= 0.25)},
    }

    fti_b = np.array([data["baseline"][s]["oe_fti"] for s in seeds])
    fti_g = np.array([data["stage2_fdm"][s]["oe_fti"] for s in seeds])
    ms_g = np.array([data["stage2_fdm"][s]["oe_ms_peak"] for s in seeds])
    rep["safety"] = {
        "d_fti_gate_minus_baseline": boot(fti_g - fti_b),
        "fti_median": {a: round(float(np.median([data[a][s]["oe_fti"] for s in seeds])), 3) for a in ["baseline", "adm15", "stage2_fdm"]},
        "fti_p90": {a: round(float(np.percentile([data[a][s]["oe_fti"] for s in seeds], 90)), 3) for a in ["baseline", "adm15", "stage2_fdm"]},
        "ms_peak_median_gate": round(float(np.median(ms_g)), 3),
        "ms_peak_p90_gate": round(float(np.percentile(ms_g, 90)), 3),
        "d_ms_peak_vs_frozen_baseline": "unavailable_step3_missing_field_collect_in_sealed_if_approved",
    }

    flagged = [s for s in seeds if data["stage2_fdm"][s].get("flagged")]
    nonflag = [s for s in seeds if not data["stage2_fdm"][s].get("flagged")]
    n_nonflag_diff = sum(data["stage2_fdm"][s]["outcome"] != data["baseline"][s]["outcome"] for s in nonflag)
    easy_flagged = sum(1 for s in flagged if easy[seeds.index(s)])
    hard_flagged = sum(1 for s in flagged if hard[seeds.index(s)])
    rec = {
        "tag": flagged and data["stage2_fdm"][flagged[0]]["tag"] or "none_flagged",
        "n_flagged": len(flagged), "easy_flagged_of_73": int(easy_flagged), "hard_flagged_of_27": int(hard_flagged),
        "hard_recall_flagged": round(hard_flagged / max(nh, 1), 4),
        "easy_fpr_flagged": round(easy_flagged / max(ne, 1), 4),
        "nonflagged_count": len(nonflag), "nonflagged_outcome_diff_vs_frozen_baseline": int(n_nonflag_diff),
        "successes_on_flagged": int(sum(data["stage2_fdm"][s]["outcome"] == "success" for s in flagged)),
        "marked_hard_conversion": round(float(np.mean([data["stage2_fdm"][s]["outcome"] == "success" for s in flagged if hard[seeds.index(s)]])) if hard_flagged else 0.0, 4),
    }
    rep["mechanism"] = rec
    # Overall all four point gates summary (CI caveat reported alongside)
    all_point_pass = bool(r2 >= g1_thr and easy_ret["stage2_fdm"]["rate"] >= 0.92
                          and hard_rec["stage2_fdm"] >= 0.25
                          and rep["safety"]["d_fti_gate_minus_baseline"][1] < 0)
    rep["all_point_gates_pass_except_ms_missing_field"] = all_point_pass

    with open(f"{HERE}/stage2_fdm_analysis.json", "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)

    lines = [f"n_paired={len(seeds)}"]
    for a in arms:
        lines.append(f"  {a:14s}: {rep['arms'][a]['succ']}/100 = {rep['arms'][a]['rate']:.3f}")
    lines.append("配对 Δ（stage2_fdm − 对照）:")
    for a, v in rep["stage2_minus"].items():
        lines.append(f"  vs {a:8s}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    lines.append(f"easy: gate={easy_ret['stage2_fdm']['rate']:.3f} {easy_ret['stage2_fdm']['ci']} CI状态={easy_ret['stage2_fdm']['gate_ci_lower_ge_092']}")
    lines.append(f"hard: gate={hard_rec['stage2_fdm']} ({rep['hard_succ_counts']['stage2_fdm']}/27) vs adm15={hard_rec['adm15']} rung1={hard_rec['rung1']}")
    lines.append(f"门预演: {json.dumps(rep['gates_preview'], ensure_ascii=False)}")
    lines.append(f"G3 Δoe_fti: {rep['safety']['d_fti_gate_minus_baseline']} (要求CI上界<0); oe_ms_peak={rep['safety']['d_ms_peak_vs_frozen_baseline']}")
    lines.append(f"机制: {json.dumps(rec, ensure_ascii=False)}")
    lines.append(f"all_point_gates_pass_except_ms_missing_field = {all_point_pass}")
    summary = "\n".join(lines)
    print(summary, flush=True)
    with open(f"{HERE}/STAGE2_FDM_AUTO_SUMMARY.md", "w") as f:
        f.write(f"# Stage 2 FDM 验证段自动摘要（{time.strftime('%Y-%m-%d %H:%M')}）\n\n```\n{summary}\n```\n")
    print("STAGE2_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()

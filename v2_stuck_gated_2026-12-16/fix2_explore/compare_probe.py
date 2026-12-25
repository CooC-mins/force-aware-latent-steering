import json
import os
import sys
import numpy as np

BASE = "/data/coding/dsrl"
S3 = f"{BASE}/v2_stuck_gated_2026-12-16/step3_rung1"
FIX1 = f"{BASE}/v2_stuck_gated_2026-12-16/step4_rung2_fix1"
EXP = f"{BASE}/v2_stuck_gated_2026-12-16/fix2_explore"


def load(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[r["ep_seed"]] = r
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None, None]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(p, 4), round((c - s) / d, 4), round((c + s) / d, 4)]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "fresh_from0"
    b = load(f"{S3}/step3_baseline.jsonl")
    ad = load(f"{S3}/step3_adm15.jsonl")
    r1 = load(f"{S3}/step3_rung1.jsonl")
    pr = load(f"{EXP}/{tag}.jsonl")
    ss_path = f"{FIX1}/step4_rung2_sampled.jsonl"
    r2s = load(ss_path) if os.path.exists(ss_path) else {}
    seeds = sorted(set(b) & set(ad) & set(pr))
    rng = np.random.default_rng(20261223)

    def succ(d):
        return np.array([d[s]["outcome"] == "success" for s in seeds], dtype=float)

    sb, sa, sr, sp = succ(b), succ(ad), succ(r1), succ(pr)
    ss = succ(r2s) if r2s and len(r2s) == 100 else None

    def boot(deltas):
        idx = rng.integers(0, len(deltas), size=(10000, len(deltas)))
        m = deltas[idx].mean(axis=1)
        return [round(float(deltas.mean()), 4), round(float(np.percentile(m, 2.5)), 4),
                round(float(np.percentile(m, 97.5)), 4)]

    easy = sb == 1
    hard = sb == 0
    ne, nh = int(easy.sum()), int(hard.sum())
    easy_ok = int((sp == 1)[easy].sum())
    hard_ok = int((sp == 1)[hard].sum())

    fti_b = np.array([b[s]["oe_fti"] for s in seeds])
    fti_p = np.array([pr[s]["oe_fti"] for s in seeds])
    fti_ad = np.array([ad[s]["oe_fti"] for s in seeds])
    ms_ad = np.array([ad[s]["oe_ms_peak"] for s in seeds]) if "oe_ms_peak" in ad[seeds[0]] else None
    ms_p = np.array([pr[s]["oe_ms_peak"] for s in seeds])

    rep = {
        "probe": tag, "n_paired": len(seeds),
        "exploratory_dev_diagnostic_not_preregistered_gate": True,
        "succ": {"baseline": int(sb.sum()), "adm15": int(sa.sum()),
                 "rung1": int(sr.sum()), "probe": int(sp.sum())},
        "probe_minus": {"baseline": boot(sp - sb), "adm15": boot(sp - sa), "rung1": boot(sp - sr)},
        "easy": {"n": ne, "probe_succ": easy_ok, "retention_ci": wilson(easy_ok, ne),
                 "gate_ci_lower_ge_092": "PASS" if wilson(easy_ok, ne)[1] >= 0.92 else "INDETERMINATE/FAIL"},
        "hard": {"n": nh, "probe_succ": hard_ok, "rate": round(hard_ok / max(nh, 1), 4),
                 "ge_025_point_est": bool(hard_ok / max(nh, 1) >= 0.25)},
        "g1_succ_thresh_point_est": round(max(sb.mean() + 0.02, sa.mean() + 0.05), 4),
        "g1_point_est_pass": bool(sp.mean() >= max(sb.mean() + 0.02, sa.mean() + 0.05)),
        "fti": {"baseline_med": round(float(np.median(fti_b)), 2),
                "adm15_med": round(float(np.median(fti_ad)), 2),
                "probe_med": round(float(np.median(fti_p)), 2),
                "probe_p90": round(float(np.percentile(fti_p, 90)), 2),
                "baseline_p90": round(float(np.percentile(fti_b, 90)), 2),
                "probe_minus_baseline_ci": boot(fti_p - fti_b),
                "probe_minus_adm15_ci": boot(fti_p - fti_ad)},
        "ms_peak": {"probe_med": round(float(np.median(ms_p)), 2),
                    "probe_p90": round(float(np.percentile(ms_p, 90)), 2),
                    "adm15_med": round(float(np.median(ms_ad)), 2) if ms_ad is not None else None},
    }
    if ss is not None:
        rep["succ"]["fix1_rung2_sampled"] = int(ss.sum())
        rep["probe_minus"]["fix1_rung2_sampled"] = boot(sp - ss)

    out = f"{EXP}/{tag}_summary.json"
    with open(out, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

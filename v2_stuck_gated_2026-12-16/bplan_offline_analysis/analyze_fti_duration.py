#!/usr/bin/env python3
"""离线拆解 oe_fti 的“回合时长混淆”与跨进程漂移（纯 CPU 读冻结 jsonl，零新仿真）。

f_mean 在冻结 chunks 第 4 列（索引 3），ACT*DT*f_mean 精确重建每 chunk FTI（实测最大重建误差 ~0.0011）。
"""
import hashlib
import json
import numpy as np

ROOT = "/data/coding/dsrl/v2_stuck_gated_2026-12-16"
HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
ACT, DT = 4, 0.05


def load(p):
    return {r["ep_seed"]: r for r in (json.loads(l) for l in open(p))}


def main():
    base = load(f"{ROOT}/step3_rung1/step3_baseline.jsonl")
    arms = {
        "gate_search_v1": load(f"{ROOT}/gate_search_v1/dev_gate_search_v1.jsonl"),
        "adm15": load(f"{ROOT}/step3_rung1/step3_adm15.jsonl"),
        "rung1": load(f"{ROOT}/step3_rung1/step3_rung1.jsonl"),
        "rung2_fix1": load(f"{ROOT}/step4_rung2_fix1/step4_rung2.jsonl"),
    }
    rng = np.random.default_rng(20261225)

    def ci(d):
        d = np.asarray(d, dtype=np.float64)
        idx = rng.integers(0, len(d), (10000, len(d)))
        m = d[idx].mean(axis=1)
        return [round(float(d.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]

    out = {}
    for name, arm in arms.items():
        pairs = []
        max_err = 0.0
        for s in sorted(base):
            b, g = base[s], arm[s]
            for r in (b, g):
                rec = sum(ACT * DT * float(c[3]) for c in r["chunks"])
                max_err = max(max_err, abs(rec - r["oe_fti"]))
            nmin = min(g["n_chunks"], b["n_chunks"])
            bc = sum(ACT * DT * float(c[3]) for c in b["chunks"] if 20 <= c[0] < nmin)
            gc = sum(ACT * DT * float(c[3]) for c in g["chunks"] if 20 <= c[0] < nmin)
            pairs.append(dict(
                ep_seed=s,
                flagged=bool(g.get("flagged", True)),
                dur_b=b["n_chunks"] * ACT * DT, dur_g=g["n_chunks"] * ACT * DT,
                rate_b=b["oe_fti"] / (b["n_chunks"] * ACT * DT),
                rate_g=g["oe_fti"] / (g["n_chunks"] * ACT * DT),
                fti_b=b["oe_fti"], fti_g=g["oe_fti"],
                post_common_b=bc, post_common_g=gc,
            ))
        out[name] = {"max_recon_err": round(max_err, 5), "groups": {}}
        groups = {"all": pairs}
        if name == "gate_search_v1":
            groups["flagged_only"] = [p for p in pairs if p["flagged"]]
            groups["unflagged_only"] = [p for p in pairs if not p["flagged"]]
        for gname, sub in groups.items():
            out[name]["groups"][gname] = dict(
                n=len(sub),
                mean_dur_diff_s=round(float(np.mean([p["dur_g"] - p["dur_b"] for p in sub])), 4),
                total_d_fti_ci=ci([p["fti_g"] - p["fti_b"] for p in sub]),
                force_rate_N_ci=ci([p["rate_g"] - p["rate_b"] for p in sub]),
                postK_common_window_d_fti_ci=ci([p["post_common_g"] - p["post_common_b"] for p in sub]),
            )
    res = dict(
        created=__import__("time").strftime("%F %T"),
        note="post-hoc offline decomposition from frozen per-chunk f_mean (ACT*DT*f_mean); duration = n_chunks*ACT*DT",
        results=out,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(f"{HERE}/fti_duration_decomposition.json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("WROTE fti_duration_decomposition.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 1b 严格统计（IPW + Bonferroni α=0.05/3 双侧 CI，唯一主检验阈值 τ=0.30）。"""
import hashlib
import json
import os
import numpy as np
from fdm_core import FDM_VARIANTS

HERE = os.path.dirname(os.path.abspath(__file__))
B = 10000
BOOT_SEED = 20261223
PRIMARY_TAU = 0.30
BONF_ALPHA = 0.05
M_CAND = 3
LO_Q = 100.0 * (BONF_ALPHA / (2 * M_CAND))
HI_Q = 100.0 * (1.0 - BONF_ALPHA / (2 * M_CAND))


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - s) / d, 4), round((c + s) / d, 4)]


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def main():
    rows = [json.loads(l) for l in open(f"{HERE}/fdm_branches.jsonl")]
    by = {}
    for r in rows:
        by.setdefault(r["ep_seed"], {})[r["tag"]] = r
    tags = list(FDM_VARIANTS.keys())
    complete = sorted(s for s in by if all(t in by[s] for t in tags))
    assert len(complete) == 193, f"incomplete FDM states: {len(complete)}/193"

    y_hard = np.array([bool(by[complete[i]]["FDM_A"]["label_hard"]) for i in range(len(complete))])
    p_oof = np.array([float(by[complete[i]]["FDM_A"]["p_fail_oof"]) for i in range(len(complete))])
    fti_b = np.array([float(by[complete[i]]["FDM_A"]["baseline_oe_fti"]) for i in range(len(complete))])
    ms_b = np.array([float(by[complete[i]]["FDM_A"]["baseline_oe_ms_peak"]) for i in range(len(complete))])
    base_s = np.array([bool(by[complete[i]]["FDM_A"]["base_success"]) for i in range(len(complete))])
    n_easy_sample = int((~y_hard).sum())
    # training population = 133 hard + 367 easy -> HT weights 1 and 367/n_easy_sample
    w_ht = np.array([1.0 if h else (367.0 / n_easy_sample) for h in y_hard])
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(complete), size=(B, len(complete)))
    sw = w_ht[idx]

    def ipw_boot_ci(d):
        vals = d[idx]
        means = (vals * sw).sum(axis=1) / sw.sum(axis=1)
        mean_pt = float((d * w_ht).sum() / w_ht.sum())
        return [round(mean_pt, 3), round(float(np.percentile(means, LO_Q)), 3),
                round(float(np.percentile(means, HI_Q)), 3)]

    out_variants = {}
    for tag in tags:
        P = by
        b_succ = np.array([bool(by[s][tag]["success"]) for s in complete])
        b_fti = np.array([float(by[s][tag]["oe_fti_total"]) for s in complete])
        b_ms = np.array([float(by[s][tag]["oe_ms_peak_total"]) for s in complete])

        def eval_tau(tau):
            flag = p_oof >= tau
            fin_s = np.where(flag, b_succ, base_s)
            fin_f = np.where(flag, b_fti, fti_b)
            fin_m = np.where(flag, b_ms, ms_b)
            er = float(fin_s[~y_hard].mean())
            hr_e2e = float(fin_s[y_hard].mean())
            fl_h = flag & y_hard
            n_fl_h = int(fl_h.sum())
            mhc = float(b_succ[fl_h].mean()) if n_fl_h else 0.0
            fci = ipw_boot_ci(fin_f - fti_b)
            mci = ipw_boot_ci(fin_m - ms_b)
            return dict(
                tau=tau, n_flag=int(flag.sum()), n_flag_hard=n_fl_h, n_flag_easy=int((flag & ~y_hard).sum()),
                marked_hard_conv=round(mhc, 4), marked_hard_ci=wilson(int(b_succ[fl_h].sum()), n_fl_h),
                hard_rec_e2e=round(hr_e2e, 4), hard_e2e_succ=int(fin_s[y_hard].sum()), n_hard=int(y_hard.sum()),
                easy_ret=round(er, 4), easy_wilson=wilson(int(fin_s[~y_hard].sum()), int((~y_hard).sum())),
                ipw_d_fti_pt_and_bonf_ci=fci, ipw_d_ms_pt_and_bonf_ci=mci,
                pass_full=bool(mhc >= 0.32 and er >= 0.94 and fci[2] < 0 and mci[2] < 0),
                pass_without_ms_gate=bool(mhc >= 0.32 and er >= 0.94 and fci[2] < 0),
            )

        out_variants[tag] = dict(primary_tau030=eval_tau(PRIMARY_TAU),
                                 descriptive_tau_grid={str(t): eval_tau(t) for t in [0.2, 0.25, 0.4, 0.5, 0.6]})

    passing = [t for t in tags if out_variants[t]["primary_tau030"]["pass_full"]]
    passing_no_ms = [t for t in tags if out_variants[t]["primary_tau030"]["pass_without_ms_gate"]]
    selected = None
    if passing:
        selected = max(passing, key=lambda t: (out_variants[t]["primary_tau030"]["marked_hard_conv"],
                                              out_variants[t]["primary_tau030"]["easy_ret"]))

    summary = dict(
        created=__import__("time").strftime("%F %T"),
        primary_tau=PRIMARY_TAU, bonf_two_sided_ci_pct=[round(LO_Q, 3), round(HI_Q, 3)], m_candidates=M_CAND,
        criterion="pass_full: marked_hard_conv>=0.32 & IPW easy_ret>=0.94 & IPW FTI Bonf CI upper<0 & IPW MS_peak Bonf CI upper<0",
        selected_for_stage2=selected,
        passing_full=passing, passing_if_ms_not_required=passing_no_ms,
        stop_loss_triggered=(selected is None),
        variants=out_variants,
        fdm_core_sha256_16=sha256_16(f"{HERE}/fdm_core.py"),
        run_script_sha256_16=sha256_16(f"{HERE}/run_fdm_study.py"),
        analyze_script_sha256_16=sha256_16(os.path.abspath(__file__)),
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(f"{HERE}/fdm_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in ("primary_tau", "bonf_two_sided_ci_pct", "selected_for_stage2",
                                               "passing_full", "passing_if_ms_not_required", "stop_loss_triggered")}, indent=2), flush=True)
    for t in tags:
        print(t, json.dumps(out_variants[t]["primary_tau030"], ensure_ascii=False), flush=True)
    print("FDM_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()

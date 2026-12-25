#!/usr/bin/env python3
"""B 计划离线证据整合（纯 CPU，只读既有冻结 jsonl，零新仿真、零 dev/sealed 触碰）。

分析性质：对已冻结数据进行事后描述性/机制一致性分析（5 policy_seed 分层 + 时间截断口径敏感性），
不改动任何既有冻结门或结论，也不充当新预注册的确证性门检验。
"""
import hashlib
import json
import os
import numpy as np

ROOT = "/data/coding/dsrl/v2_stuck_gated_2026-12-16"
HERE = os.path.dirname(os.path.abspath(__file__))

FILES = {
    "dev_baseline": f"{ROOT}/step3_rung1/step3_baseline.jsonl",
    "dev_rung1": f"{ROOT}/step3_rung1/step3_rung1.jsonl",
    "dev_adm15": f"{ROOT}/step3_rung1/step3_adm15.jsonl",
    "dev_spiral": f"{ROOT}/step3_rung1/step3_spiral.jsonl",
    "dev_rung2_fix1": f"{ROOT}/step4_rung2_fix1/step4_rung2.jsonl",
    "dev_gs_v1": f"{ROOT}/gate_search_v1/dev_gate_search_v1.jsonl",
    "tr_w0": f"{ROOT}/search_study_v1/w0_adm15_branches.jsonl",
    "tr_stage1": f"{ROOT}/search_study_v1/search_study_branches.jsonl",
    "tr_fdm": f"{ROOT}/search_study_fdm/fdm_branches.jsonl",
    "fdm_summary": f"{ROOT}/search_study_fdm/fdm_summary.json",
}


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def load(p):
    return [json.loads(l) for l in open(p)]


def succ(r):
    return bool(r.get("success", r.get("outcome") == "success"))


def fs_chunk(r):
    return r.get("first_succ_chunk", r.get("first_succ_total_chunk"))


def succ_by(r, c):
    return succ(r) and fs_chunk(r) is not None and fs_chunk(r) <= c


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - s) / d, 4), round((c + s) / d, 4)]


def main():
    D = {k: load(p) for k, p in FILES.items() if k != "fdm_summary"}
    fsum = json.load(open(FILES["fdm_summary"]))

    # ---- A. Dev GateSearch v1 vs paired baseline, stratified by policy_seed ----
    base = {r["ep_seed"]: r for r in D["dev_baseline"]}
    gs = {r["ep_seed"]: r for r in D["dev_gs_v1"]}
    assert len(base) == 100 and len(gs) == 100
    all_seeds = sorted(base)
    is_hard = {s: (base[s]["outcome"] != "success") for s in all_seeds}

    # identity check on unflagged
    unflag = [s for s in all_seeds if not gs[s]["flagged"]]
    max_fti_diff_unflag = max(abs(gs[s]["oe_fti"] - base[s]["oe_fti"]) for s in unflag)
    n_outcome_diff_unflag = sum(int(succ(gs[s]) != succ(base[s])) for s in unflag)

    dev_per_ps = {}
    for ps in [1, 2, 3, 4, 5]:
        sub = [s for s in all_seeds if base[s]["policy_seed"] == ps]
        hard_s = [s for s in sub if is_hard[s]]
        easy_s = [s for s in sub if not is_hard[s]]
        fl_s = [s for s in sub if gs[s]["flagged"]]
        fl_h = [s for s in fl_s if is_hard[s]]
        fci_s = [s for s in fl_s if not is_hard[s]]
        dev_per_ps[str(ps)] = dict(
            n=len(sub), base_succ=sum(succ(base[s]) for s in sub),
            gs_succ=sum(succ(gs[s]) for s in sub),
            n_hard=len(hard_s),
            gs_hard_rec=sum(succ(gs[s]) for s in hard_s),
            gs_flagged=len(fl_s), gs_flagged_hard=len(fl_h),
            gs_flagged_hard_succ=sum(succ(gs[s]) for s in fl_h),
            gs_flagged_easy=len(fci_s), gs_flagged_easy_succ=sum(succ(gs[s]) for s in fci_s),
            gs_overall_d_fti_mean=round(float(np.mean([gs[s]["oe_fti"] - base[s]["oe_fti"] for s in sub])), 3),
            gs_flagged_d_fti_mean=round(float(np.mean([gs[s]["oe_fti"] - base[s]["oe_fti"] for s in fl_s])), 3) if fl_s else None,
        )

    # ---- B. Step4 fix1 (rung2 point-mean mu) per ps ----
    rung2 = {r["ep_seed"]: r for r in D["dev_rung2_fix1"]}
    rung2_per_ps = {}
    for ps in [1, 2, 3, 4, 5]:
        sub = [s for s in all_seeds if base[s]["policy_seed"] == ps]
        hard_s = [s for s in sub if is_hard[s]]
        rung2_per_ps[str(ps)] = dict(
            succ_all=sum(succ(rung2[s]) for s in sub), n_all=len(sub),
            succ_hard=sum(succ(rung2[s]) for s in hard_s), n_hard=len(hard_s),
            w_norm_mean=round(float(np.nanmean([rung2[s]["w_norm_mean"] for s in sub if rung2[s]["w_norm_mean"] is not None])), 3) if any(rung2[s]["w_norm_mean"] is not None for s in sub) else None,
        )

    # ---- C. Training 193-state studies stratified by ps ----
    w0 = [r for r in D["tr_w0"]]
    # w0 covers the same 193 states (check count)
    tr_ps = {}
    s1_hold4 = [r for r in D["tr_stage1"] if r["hold"] == 4]
    p_oof_map = {r["ep_seed"]: r["p_fail_oof"] for r in s1_hold4}
    fdm_by_tag = {}
    for r in D["tr_fdm"]:
        fdm_by_tag.setdefault(r["tag"], []).append(r)

    def is_hr(r):
        return bool(r["label_hard"]) if "label_hard" in r else (not bool(r["base_success"]))

    def branch_ps_stats(rows, is_fdm=False):
        out = {}
        for ps in [1, 2, 3, 4, 5]:
            sub = [r for r in rows if r["policy_seed"] == ps]
            h = [r for r in sub if is_hr(r)]
            e = [r for r in sub if not is_hr(r)]
            fl_h = [r for r in h if r["p_fail_oof"] >= 0.30]
            fl_e = [r for r in e if r["p_fail_oof"] >= 0.30]
            if is_fdm:
                # exact prereg e2e definition: unflagged hard -> 0, unflagged easy -> base_success
                fin_e = [succ(r) if r["p_fail_oof"] >= 0.30 else r["base_success"] for r in e]
            else:
                fin_e = [succ(r) for r in e]
            out[str(ps)] = dict(
                n_hard=len(h), hard_branch_succ=sum(succ(r) for r in h),
                n_flag_hard=len(fl_h), flag_hard_succ=sum(succ(r) for r in fl_h),
                flag_hard_conv=round(sum(succ(r) for r in fl_h) / len(fl_h), 4) if fl_h else None,
                easy_ret=round(sum(fin_e) / len(e), 4) if e else None,
            )
        return out

    w0_ps = branch_ps_stats(w0)
    s1_h4_ps = branch_ps_stats(s1_hold4)
    fdm_ps = {t: branch_ps_stats(rs, is_fdm=True) for t, rs in sorted(fdm_by_tag.items())}

    # ---- D. Time-cutoff sensitivity ("限时主动解卡 vs 迟发甩入") ----
    cutoffs = [25, 30, 40, 50, 60, 80, 100]
    dev_cut = {}
    for name in ["dev_baseline", "dev_adm15", "dev_rung1", "dev_spiral", "dev_rung2_fix1", "dev_gs_v1"]:
        rows = D[name]
        row_out = {}
        for c in cutoffs:
            n_all = sum(succ_by(r, c) for r in rows)
            n_hard = sum(1 for r in rows if is_hard[r["ep_seed"]] and succ_by(r, c))
            row_out[str(c)] = dict(all_succ=n_all, all_rate=round(n_all / 100, 4),
                                   base_hard_succ=n_hard, base_hard_rate=round(n_hard / len([s for s in all_seeds if is_hard[s]]), 4))
        # late success concentration: among hard successes, how many occur after chunk 60
        hs = [r for r in rows if is_hard[r["ep_seed"]] and succ(r)]
        fss = [fs_chunk(r) for r in hs]
        row_out["hard_succ_first_chunk_median"] = float(np.median(fss)) if fss else None
        row_out["hard_succ_after_60_frac"] = round(sum(1 for x in fss if x > 60) / len(fss), 4) if fss else None
        dev_cut[name] = row_out

    # training 133 hard branches cutoff curves
    def branch_cut(rows):
        h = [r for r in rows if is_hr(r)]
        out = {}
        for c in cutoffs:
            k = sum(succ_by(r, c) for r in h)
            out[str(c)] = dict(k=k, rate=round(k / len(h), 4))
        fss = [fs_chunk(r) for r in h if succ(r)]
        out["n_hard"] = len(h)
        out["first_succ_median"] = float(np.median(fss)) if fss else None
        out["after_60_frac"] = round(sum(1 for x in fss if x > 60) / len(fss), 4) if fss else None
        return out

    train_hard_cut = {
        "w0_adm15": branch_cut(w0),
        "stage1_hold1": branch_cut([r for r in D["tr_stage1"] if r["hold"] == 1]),
        "stage1_hold2": branch_cut([r for r in D["tr_stage1"] if r["hold"] == 2]),
        "stage1_hold4": branch_cut(s1_hold4),
    }
    for t, rs in sorted(fdm_by_tag.items()):
        train_hard_cut[t] = branch_cut(rs)

    # Cross-check FDM aggregate matches fdm_summary.json (consistency audit)
    audit = {}
    for t, rs in fdm_by_tag.items():
        h_fl = [r for r in rs if is_hr(r) and r["p_fail_oof"] >= 0.30]
        mhc = round(sum(succ(r) for r in h_fl) / len(h_fl), 4)
        ref = fsum["variants"][t]["primary_tau030"]["marked_hard_conv"]
        audit[t] = dict(recomputed=mhc, summary_value=ref, match=(abs(mhc - ref) < 1e-9))

    summary = dict(
        created=__import__("time").strftime("%F %T"),
        nature="post-hoc descriptive mechanism & metric-audit analysis on frozen jsonl only; no new seeds or sims",
        input_sha256_16={k: sha16(p) for k, p in FILES.items()},
        dev_unflagged_identity=dict(n_unflagged=len(unflag), max_abs_d_fti=max_fti_diff_unflag, n_outcome_diff=n_outcome_diff_unflag),
        dev_per_ps_gate_search_v1=dev_per_ps,
        dev_rung2_fix1_per_ps=rung2_per_ps,
        train_w0_per_ps=w0_ps,
        train_stage1_hold4_per_ps=s1_h4_ps,
        train_fdm_per_ps=fdm_ps,
        dev_cutoff_sensitivity=dev_cut,
        train_hard_cutoff_sensitivity=train_hard_cut,
        fdm_consistency_audit=audit,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(f"{HERE}/offline_bplan_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("WROTE offline_bplan_summary.json; audits:", json.dumps(audit))
    print("unflagged identity:", summary["dev_unflagged_identity"])


if __name__ == "__main__":
    main()

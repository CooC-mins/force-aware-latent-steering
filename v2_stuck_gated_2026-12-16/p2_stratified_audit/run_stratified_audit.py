#!/usr/bin/env python3
"""P2 纯 CPU 事后分层一致性核查：Exp① (+5/+15mm) 与 Gap3 (R1c/R2) 的预注册 PASS 是否被单一 policy_seed 簇主导。

严格标注：事后描述性异质性核查（非预注册门），按 5 个底座簇报点估/range/中位，不做单簇显著性推断。
"""
import json
import numpy as np

V2 = "/data/coding/dsrl/v2_stuck_gated_2026-12-16"
HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))


def e_succ_str(es, ne):
    return f"{es}/{ne}"


def clean_cluster_stats(vals):
    vals = [v for v in vals if v is not None]
    return dict(min=round(min(vals), 4), median=round(float(np.median(vals)), 4), max=round(max(vals), 4))


def compute_exp1():
    rows = [json.loads(l) for l in open(f"{V2}/gap2_offset_gen/offset_gen_episodes.jsonl")]
    res = {}
    for block in ["OFF_P5", "OFF_P15"]:
        sub_b = [r for r in rows if r["block"] == block]
        per_ps = {}
        for ps in [1, 2, 3, 4, 5]:
            ss = [r for r in sub_b if r["policy_seed"] == ps]
            er = []
            easy_n = sum(1 for r in ss if r["base_success"])
            es = sum(1 for r in ss if r["base_success"] and r["gs_success"])
            dfti = float(np.mean([r["pair_deltas"]["d_fti"] for r in ss]))
            rate = float(np.mean([r["pair_deltas"]["d_rate"] for r in ss]))
            per_ps[str(ps)] = dict(easy_ret=round(es / easy_n, 4) if easy_n else None, easy_pair=f"{es}/{easy_n}",
                                   mean_d_fti=round(dfti, 3), mean_d_rate=round(rate, 3),
                                   n_flag=int(sum(r["gs_flagged"] for r in ss)))
        res[block] = dict(
            per_ps=per_ps,
            cluster_ranges=dict(
                easy_ret=clean_cluster_stats([v["easy_ret"] for v in per_ps.values()]),
                mean_d_fti=clean_cluster_stats([v["mean_d_fti"] for v in per_ps.values()]),
                mean_d_rate=clean_cluster_stats([v["mean_d_rate"] for v in per_ps.values()]),
            ),
            n_ps_with_easy_ret_ge_092=sum(1 for v in per_ps.values() if (v["easy_ret"] or 0) >= 0.92),
            n_ps_with_mean_d_fti_neg=sum(1 for v in per_ps.values() if v["mean_d_fti"] < 0),
        )
    return res


def compute_wrist():
    rows = [json.loads(l) for l in open(f"{V2}/gap3_wrist_ft/wrist_eval_episodes.jsonl")]
    res = {}
    for arm in ["Exact-GS", "R1c", "R2"]:
        per_ps = {}
        for ps in [1, 2, 3, 4, 5]:
            ss = [r for r in rows if r["policy_seed"] == ps]
            easy_n = sum(1 for r in ss if r["Baseline"]["success"])
            es = sum(1 for r in ss if r["Baseline"]["success"] and r[arm]["success"])
            dfti = float(np.mean([r[arm]["oe_fti"] - r["Baseline"]["oe_fti"] for r in ss]))
            per_ps[str(ps)] = dict(easy_ret=round(es / easy_n, 4) if easy_n else None, easy_pair=f"{es}/{easy_n}",
                                   mean_d_fti=round(dfti, 3))
        res[arm] = dict(per_ps=per_ps,
                        cluster_ranges=dict(easy_ret=clean_cluster_stats([v["easy_ret"] for v in per_ps.values()]),
                                            mean_d_fti=clean_cluster_stats([v["mean_d_fti"] for v in per_ps.values()])),
                        n_ps_with_easy_ret_ge_092=sum(1 for v in per_ps.values() if (v["easy_ret"] or 0) >= 0.92),
                        n_ps_with_mean_d_fti_neg=sum(1 for v in per_ps.values() if v["mean_d_fti"] < 0))
    return res


if __name__ == "__main__":
    out = dict(note="post-hoc descriptive 5-policy-seed cluster heterogeneity audit of frozen PASS results; NOT confirmatory per-cluster gates",
               exp1_offset=compute_exp1(), gap3_wrist=compute_wrist(),
               sealed_segment="81000-81199 UNTOUCHED")
    with open(f"{HERE}/stratified_audit.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))

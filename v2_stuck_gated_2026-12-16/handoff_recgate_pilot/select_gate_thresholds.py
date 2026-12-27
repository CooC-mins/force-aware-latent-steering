#!/usr/bin/env python3
"""仅从上一轮已完成纯训练段 pilot（760500–760619）离线选定冻结门控阈值 t_cbf / t_adm。

新门控假设：gate_clf 的 `p_fail` 是“baseline 失败风险”，高 p_fail 局往往是 CBF 也救不动的深度卡死；
因此新门改用**低失败风险未完成局才交接**（`p_fail <= t_v`，可恢复性导向门控，非在线随机搜索）。
选择规则（确定性，先于任何新种子仿真冻结）：
- 候选网格 T_GRID = 0.05, 0.10, ..., 1.00；
- 在训练段 120 局反事实指标中筛满足 `hard_rec_e2e >= 0.25` 且 `easy_ret >= 0.94`（高于 0.92 门留裕度）的 t；
- 其中按 `(succ_total, easy_ret, -t)` 字典序最大选唯一 t_v；
- 若集合为空，则退化为最大化 `min(hard_rec/0.25, easy_ret/0.94)`（平手比 easy_ret 再比 -t）并如实记录 fallback。
"""
import json
import os
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/handoff_feas_pilot/feas_branches.jsonl"
OUT = os.path.join(HERE, "gate_thresholds.json")
T_GRID = [round(0.05 * k, 2) for k in range(1, 21)]


def main():
    raw = open(SRC, "rb").read()
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines()]
    assert len(rows) == 120 and all(760500 <= r["ep_seed"] <= 760619 for r in rows)
    assert all(r["branch_executed"] for r in rows), "training rows expected all branch_executed=True"

    out = dict(
        study_type="frozen_gate_threshold_selection_from_prior_pure_training_pilot",
        source_data_path=SRC,
        source_data_sha256=hashlib.sha256(raw).hexdigest(),
        source_seed_range="760500-760619 (120 rows, pure training pilot 1 completed data)",
        new_simulations=0,
        rule_definition="flag_v = (p_fail <= t_v); evaluated at K=20 only on episodes not yet succeeded; unflagged -> baseline identity",
        t_grid=T_GRID,
        selection_rule="among training t with hard_rec_e2e>=0.25 and easy_ret>=0.94, maximize (succ_total, easy_ret, -t); else fallback max min(hard_rec/0.25, easy_ret/0.94)",
        thresholds={},
        full_grid_metrics={},
    )

    for v in ("H_CBF", "H_CBF_ADM"):
        cands = []
        for t in T_GRID:
            fl = [r["p_fail"] <= t for r in rows]
            succ = [(r[f"branch_{v}_raw"]["success"] if f else r["base"]["success"]) for r, f in zip(rows, fl)]
            hard_idx = [not r["base"]["success"] for r in rows]
            easy_idx = [r["base"]["success"] for r in rows]
            hr = sum(s for s, h in zip(succ, hard_idx) if h) / sum(hard_idx)
            er = sum(s for s, e in zip(succ, easy_idx) if e) / sum(easy_idx)
            st = sum(succ) / len(rows)
            fl_n = sum(fl)
            fl_hard = sum(1 for f, h in zip(fl, hard_idx) if f and h)
            cands.append(dict(t=t, flag_n=fl_n, flag_hard_n=fl_hard, succ_total=round(st, 6),
                              hard_rec_e2e=round(hr, 6), easy_ret=round(er, 6)))
        ok = [c for c in cands if c["hard_rec_e2e"] >= 0.25 and c["easy_ret"] >= 0.94]
        if ok:
            pick = max(ok, key=lambda c: (c["succ_total"], c["easy_ret"], -c["t"]))
            used_fallback = False
        else:
            pick = max(cands, key=lambda c: (min(c["hard_rec_e2e"] / 0.25, c["easy_ret"] / 0.94), c["easy_ret"], -c["t"]))
            used_fallback = True
        key = "t_cbf" if v == "H_CBF" else "t_adm"
        out["thresholds"][key] = pick["t"]
        out["thresholds"][f"{key}_training_metrics"] = pick
        out["thresholds"][f"{key}_used_fallback"] = used_fallback
        out["full_grid_metrics"][v] = cands

    with open(OUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    sha = hashlib.sha256(open(OUT, "rb").read()).hexdigest()[:16]
    print("GATE THRESHOLDS FROZEN sha16 =", sha)
    print("t_cbf =", out["thresholds"]["t_cbf"], "t_adm =", out["thresholds"]["t_adm"])


if __name__ == "__main__":
    main()

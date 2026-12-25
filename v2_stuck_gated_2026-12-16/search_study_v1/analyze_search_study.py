#!/usr/bin/env python3
"""Stage 1 分叉研究结果分析 + 冻结机械选参（只使用训练段数据）。"""
import hashlib
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B = 10000
BOOT_SEED = 20261223
TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]
HOLDS = [1, 2, 4]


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
    branches = [json.loads(l) for l in open(f"{HERE}/search_study_branches.jsonl")]
    # Index branches by (ep_seed, hold); assert no duplicate missing
    bmap = {(r["ep_seed"], r["hold"]): r for r in branches}
    states = sorted(set(r["ep_seed"] for r in branches))
    complete_states = [s for s in states if all((s, h) in bmap for h in HOLDS)]
    assert len(complete_states) == len(states), "incomplete branch runs; rerun to resume"
    assert len(complete_states) >= 180, f"too few complete states: {len(complete_states)}"

    # Per-state arrays for each hold, and OOF p_fail / baseline metrics from hold=1 rows
    s0 = {s: bmap[(s, 1)] for s in complete_states}
    n = len(complete_states)
    y_hard = np.array([bool(s0[s]["label_hard"]) for s in complete_states])
    p_oof = np.array([float(s0[s]["p_fail_oof"]) for s in complete_states])
    base_succ = np.array([bool(s0[s]["base_success"]) for s in complete_states])
    fti_base = np.array([float(s0[s]["baseline_oe_fti"]) for s in complete_states])
    ms_base = np.array([float(s0[s]["baseline_oe_ms_peak"]) for s in complete_states])
    idx_boot = np.random.default_rng(BOOT_SEED).integers(0, n, size=(B, n))

    n_easy = int(base_succ.sum())
    n_hard = int(y_hard.sum())

    grid = []
    for hold in HOLDS:
        succ_br = np.array([bool(bmap[(s, hold)]["success"]) for s in complete_states])
        fti_br = np.array([float(bmap[(s, hold)]["oe_fti_total"]) for s in complete_states])
        ms_br = np.array([float(bmap[(s, hold)]["oe_ms_peak_total"]) for s in complete_states])
        for tau in TAU_GRID:
            flag = p_oof >= tau
            # unflagged: exact baseline outcome & metrics; flagged: branch outcome & metrics
            fin_succ = np.where(flag, succ_br, base_succ)
            fin_fti = np.where(flag, fti_br, fti_base)
            fin_ms = np.where(flag, ms_br, ms_base)

            easy_ret = float(fin_succ[~y_hard].mean())
            hard_rec = float(fin_succ[y_hard].mean())
            df = fin_fti - fti_base
            dm = fin_ms - ms_base
            # paired bootstrap CI (deltas precomputed per candidate; same idx_boot)
            fti_m = df[idx_boot].mean(axis=1)
            ms_m = dm[idx_boot].mean(axis=1)
            grid.append(dict(
                hold=hold, tau=tau, K=20,
                easy_ret=round(easy_ret, 4), easy_ret_wilson_ci=wilson(int(fin_succ[~y_hard].sum()), n_easy),
                hard_rec=round(hard_rec, 4), hard_succ=int(fin_succ[y_hard].sum()), n_hard=n_hard,
                n_flag=int(flag.sum()),
                n_flag_hard=int((flag & y_hard).sum()), n_flag_easy=int((flag & ~y_hard).sum()),
                d_fti_mean=round(float(df.mean()), 3),
                d_fti_ci=[round(float(np.percentile(fti_m, 2.5)), 3), round(float(np.percentile(fti_m, 97.5)), 3)],
                d_ms_mean=round(float(dm.mean()), 3),
                d_ms_ci=[round(float(np.percentile(ms_m, 2.5)), 3), round(float(np.percentile(ms_m, 97.5)), 3)],
            ))

    def choose_pool(pool):
        safe = [c for c in pool if c["d_fti_ci"][1] < 0 and c["d_ms_ci"][1] < 0]
        chosen_pool = safe if safe else pool
        best = max(chosen_pool, key=lambda c: (c["hard_rec"], c["easy_ret"], -c["hold"], -c["tau"]))
        return best, bool(safe)

    poolA = [c for c in grid if c["easy_ret"] >= 0.94]
    poolB = [c for c in grid if c["easy_ret"] >= 0.93]
    if poolA:
        best, used_safe = choose_pool(poolA)
        tier = "tierA_easy>=0.94"
    elif poolB:
        best, used_safe = choose_pool(poolB)
        tier = "tierB_easy>=0.93"
    else:
        # tier C: fallback maximize 2*hard_rec + easy_ret subject to best easy pool available
        poolC = grid
        best = max(poolC, key=lambda c: (round(2 * c["hard_rec"] + c["easy_ret"], 6), c["easy_ret"], -c["hold"], -c["tau"]))
        used_safe = False
        tier = "tierC_fallback_weighted"

    n_h25 = sum(1 for c in grid if c["hard_rec"] >= 0.25)
    n_h25_e92 = sum(1 for c in grid if c["hard_rec"] >= 0.25 and c["easy_ret"] >= 0.92)

    # Per-hold summary at its best hard_rec with easy_ret>=0.92 (for report intuition)
    per_hold_best = {}
    for h in HOLDS:
        sub = [c for c in grid if c["hold"] == h and c["easy_ret"] >= 0.92]
        if sub:
            per_hold_best[str(h)] = max(sub, key=lambda c: (c["hard_rec"], c["easy_ret"]))

    selection = dict(
        created=__import__("time").strftime("%F %T"),
        selection_tier=tier, safety_subpool_used=used_safe,
        selected=dict(hold=best["hold"], K=best["K"], tau=best["tau"], reg=0.01),
        selected_metrics=best, per_hold_best_at_easy92=per_hold_best,
        n_states_used=len(complete_states), n_easy_states=n_easy, n_hard_states=n_hard,
        n_grid_points=len(grid), n_points_hard_ge_025=n_h25, n_points_hard25_and_easy92=n_h25_e92,
        top10_hard_rec_with_easy92=sorted([c for c in grid if c["easy_ret"] >= 0.92],
                                         key=lambda c: (-c["hard_rec"], -c["easy_ret"]))[:10],
        study_clf_sha256_16=sha256_16(f"{HERE}/study_clf.npz"),
        study_script_sha256_16=sha256_16(f"{HERE}/run_search_study.py"),
        analyze_script_sha256_16=sha256_16(os.path.abspath(__file__)),
        feature_script_sha256_16=sha256_16("/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1/gate_features.py"),
        sealed_segment="81000-81199 UNTOUCHED",
        dev_stage2_status="NOT RUN YET",
    )
    with open(f"{HERE}/study_selection.json", "w") as f:
        json.dump(selection, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: selection[k] for k in ("selection_tier", "safety_subpool_used", "selected",
                                               "n_states_used", "n_easy_states", "n_hard_states",
                                               "n_points_hard_ge_025", "n_points_hard25_and_easy92")}, indent=2), flush=True)
    print("selected_metrics:", json.dumps(best, ensure_ascii=False), flush=True)
    print("per_hold_best_at_easy92:", json.dumps(per_hold_best, ensure_ascii=False), flush=True)
    print("STUDY_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()

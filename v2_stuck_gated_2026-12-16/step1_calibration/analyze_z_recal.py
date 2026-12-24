#!/usr/bin/env python3
"""z 口径离线复核分析（DeepSeek 阻断级④，Step 3 前置）。

输入：z_recal_episodes.jsonl（z_recal_run.py 产出，标称 adm15 无干预旁观采集，
      逐 chunk [ci, eef_z, disp_step_mm, f_mean, succeeded]）。
方法：在同一批局上离线重放两种 A 档口径（B/C 档两口径相同）：
  z    : w3 平均力 >= 8N 且 z[c]-z[c-3] > -0.0015m（运行时口径，dz_stall_max=0.0015）
  disp : w3 平均力 >= 8N 且 w3 平均逐步位移 <= 0.2mm（Step 1 归档标定口径）
指标：
  FPR  = 成功局中「首次成功 chunk 之前被锁存」比例（物理口径，目标 <= 10%）
  Recall = 失败局被锁存比例（目标 ≈ 1）
健全性：z 口径离线重放的锁存点必须与运行时旁观记录的 latch_chunk 完全一致。
"""
import json, os, sys
import numpy as np

OUTDIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step1_calibration"
LOG = os.path.join(OUTDIR, "z_recal_episodes.jsonl")
MC, WIN = 18, 3
F_MIN, D_MAX, DZ_MAX = 8.0, 0.2, 0.0015
T1, WT, F_LO, T2 = 60, 10, 2.0, 80


def replay(chunks, mode, dz_max=DZ_MAX, f_min=F_MIN):
    """离线重放分层锁存。返回 (latch_chunk, tier) 或 (None, None)。"""
    z = np.array([c[1] for c in chunks])
    disp = np.array([c[2] for c in chunks])
    f = np.array([c[3] for c in chunks])
    succ = np.array([c[4] for c in chunks], dtype=bool)
    fsc = int(np.argmax(succ)) if succ.any() else 10**9
    n = len(chunks)
    for c in range(MC, min(fsc, n)):
        if c >= WIN - 1 and f[c-2:c+1].mean() >= f_min:
            if mode == "z":
                if (z[c] - z[c-WIN]) > -dz_max:      # 与运行时 deque(window+1) 一致
                    return c, "A_early"
            else:
                if disp[c-2:c+1].mean() <= D_MAX:
                    return c, "A_early"
        if c >= T1 and f[max(0, c-WT+1):c+1].max() >= F_LO:
            return c, "B_timeout_contact"
        if c >= T2:
            return c, "C_catchall"
    return None, None


def metrics(eps, mode, **kw):
    succ_eps = [r for r in eps if r["outcome"] == "success"]
    fail_eps = [r for r in eps if r["outcome"] == "fail"]
    fpr_hits, rec_hits, tiers, latch_cs = 0, 0, {}, []
    for r in succ_eps:
        lc, tier = replay(r["chunks"], mode, **kw)
        if lc is not None:
            fpr_hits += 1
            tiers[tier] = tiers.get(tier, 0) + 1
    for r in fail_eps:
        lc, tier = replay(r["chunks"], mode, **kw)
        if lc is not None:
            rec_hits += 1
            latch_cs.append(lc)
    return dict(FPR=wilson(fpr_hits, len(succ_eps)), Recall=wilson(rec_hits, len(fail_eps)),
                fpr_k=fpr_hits, n_succ=len(succ_eps), rec_k=rec_hits, n_fail=len(fail_eps),
                fpr_tiers=tiers,
                latch_chunk_median=float(np.median(latch_cs)) if latch_cs else None)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - s) / d, (c + s) / d


def main():
    eps = [json.loads(l) for l in open(LOG)]
    print(f"episodes: {len(eps)}")

    # 健全性：z 口径重放 vs 运行时旁观记录
    mismatch = []
    for r in eps:
        lc, _t = replay(r["chunks"], "z")
        if lc != r["latch_chunk"]:
            mismatch.append((r["ep_seed"], r["latch_chunk"], lc))
    sanity_ok = len(mismatch) == 0
    print(f"sanity replay==runtime: {'PASS' if sanity_ok else 'FAIL ' + str(mismatch[:5])}")

    out = {"n_episodes": len(eps), "sanity_replay_eq_runtime": sanity_ok}
    for mode in ["z", "disp"]:
        succ_eps = [r for r in eps if r["outcome"] == "success"]
        fail_eps = [r for r in eps if r["outcome"] == "fail"]
        fpr_hits, rec_hits, tiers = 0, 0, {}
        latch_gap = []   # first_succ_chunk - latch_chunk（误伤提前量）
        for r in succ_eps:
            lc, tier = replay(r["chunks"], mode)
            if lc is not None:                      # replay 已在 fsc 前截断
                fpr_hits += 1
                tiers[tier] = tiers.get(tier, 0) + 1
                latch_gap.append(r["first_succ_chunk"] - lc)
        for r in fail_eps:
            lc, tier = replay(r["chunks"], mode)
            if lc is not None:
                rec_hits += 1
        fpr = wilson(fpr_hits, len(succ_eps))
        rec_ = wilson(rec_hits, len(fail_eps))
        out[mode] = dict(
            n_succ=len(succ_eps), n_fail=len(fail_eps),
            FPR=dict(k=fpr_hits, p=round(fpr[0], 4), ci=[round(fpr[1], 4), round(fpr[2], 4)]),
            Recall=dict(k=rec_hits, p=round(rec_[0], 4), ci=[round(rec_[1], 4), round(rec_[2], 4)]),
            fpr_tiers=tiers,
            latch_gap_median=float(np.median(latch_gap)) if latch_gap else None,
        )
        print(f"[{mode}] FPR {fpr_hits}/{len(succ_eps)} = {fpr[0]:.3f} "
              f"[{fpr[1]:.3f},{fpr[2]:.3f}]  tiers={tiers}  "
              f"Recall {rec_hits}/{len(fail_eps)} = {rec_[0]:.3f}")
    out["gate_FPR_le_10pct"] = {m: out[m]["FPR"]["p"] <= 0.10 for m in ["z", "disp"]}

    # ---- dz_stall_max 网格搜索：z 口径达 FPR<=10% 的参数候选（DeepSeek 阻断④处置） ----
    print("\n== dz_stall_max 网格（z 口径，B/C 档不变） ==")
    grid = []
    for dz in [0.0003, 0.0005, 0.0008, 0.001, 0.0015, 0.002]:
        for fm in [8.0, 10.0]:
            mt = metrics(eps, "z", dz_max=dz, f_min=fm)
            row = dict(dz_stall_max=dz, f_contact_min=fm,
                       FPR=round(mt["FPR"][0], 4), FPR_ci=[round(mt["FPR"][1], 4), round(mt["FPR"][2], 4)],
                       Recall=round(mt["Recall"][0], 4),
                       latch_chunk_median=mt["latch_chunk_median"], fpr_tiers=mt["fpr_tiers"])
            grid.append(row)
            ok = "✓" if mt["FPR"][0] <= 0.10 else "✗"
            print(f"  dz={dz:.4f} f_min={fm:.0f}: FPR={mt['FPR'][0]:.3f} {ok} "
                  f"Recall={mt['Recall'][0]:.3f} latch_med={mt['latch_chunk_median']}")
    out["dz_grid"] = grid
    path = os.path.join(OUTDIR, "z_recal_analysis.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("->", path)


if __name__ == "__main__":
    main()

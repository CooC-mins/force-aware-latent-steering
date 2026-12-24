#!/usr/bin/env python
"""
Step 1 (v2, 2026-12-16): StuckDetector 离线标定 v2 —— 分层设计。

诊断结论（diagnose.py / diagnose2.py）：
  - 纯「接触力 + 位移停滞」窗口判据召回上限 ~0.65：19–25% hard 失败局（走丢/未压上柱顶）
    在 chunk>=18 后从未达到 >=4N 接触力，接触类特征物理上无法覆盖；
  - easy 局 adm15 首次成功 chunk 分位：p50=29, p90=42, p95=52, p99=80 → 超时兜底阈值
    取 T1=60 时仅 ~3–4% easy 局尚未成功；
  - easy∩adm15失败 共 20/373 (5.4%)：这些局物理上确实需要恢复接管，严格口径计入 FPR，
    物理口径记为正确触发，报告双口径。

分层锁存规则（chunk 级，c >= min_chunk_idx，且尚未成功）：
  A) 早期精确触发：w3 平均接触力 >= f_min 且 w3 平均逐步位移 <= d_max（卡阻压在柱顶）
  B) 超时兜底(接触证据)：c >= T1 且最近 Wt 个 chunk 内 max 接触力 >= f_lo
  C) 安全网：c >= T2（无条件；保证 Recall->1，代价是剩余恢复时间很短）

FPR 双口径：
  strict   = easy 局中「首次成功前锁存」比例（含 easy∩adm15失败 的 5.4% 正确触发）
  physical = easy∩adm15成功 局中「首次成功前锁存」比例（真正误劫持）
"""
import json
import os
import numpy as np

ROOT = "/data/coding/dsrl"
PHASE0 = os.path.join(ROOT, "m1_gate_2026-12-07/phase0")
OUTDIR = os.path.join(ROOT, "v2_stuck_gated_2026-12-16/step1_calibration")
ACT = 4
WINDOW = 3


def load_eps(arm):
    eps = {}
    for ps in range(1, 6):
        with open(os.path.join(PHASE0, f"episodes_s{ps}_{arm}.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                eps[(r["policy_seed"], r["ep_seed"])] = r
    return eps


def chunk_feat(rec, col):
    a = np.array([s[col] for s in rec["steps"]], dtype=float)
    return a.reshape(len(a) // ACT, ACT).mean(axis=1)


def latch(cmf, cmd, fsc, mc, f_min, d_max, T1, Wt, f_lo, T2):
    """返回 (latch_chunk, tier) 或 (None, None)。fsc=首次成功chunk（None 视为 +inf）。"""
    end = fsc if fsc is not None else 10**9
    n = len(cmf)
    for c in range(mc, min(end, n)):
        if c >= WINDOW - 1 and cmf[c-2:c+1].mean() >= f_min and cmd[c-2:c+1].mean() <= d_max:
            return c, "A_early"
        if T1 is not None and c >= T1:
            lo = max(0, c - Wt + 1)
            if cmf[lo:c+1].max() >= f_lo:
                return c, "B_timeout_contact"
        if T2 is not None and c >= T2:
            return c, "C_catchall"
    return None, None


def evaluate(keys, feats, easy, succ, params):
    mc, f_min, d_max, T1, Wt, f_lo, T2 = params
    easy_ks = [k for k in keys if easy[k]]
    hf_ks = [k for k in keys if not easy[k] and not succ[k]]
    fp_strict = fp_phys = 0
    for k in easy_ks:
        ft = feats[k]
        lc, _ = latch(ft["cmf"], ft["cmd"], ft["fsc"], *params)
        if lc is not None:
            fp_strict += 1
            if ft["succ"]:
                fp_phys += 1
    tp = 0
    latches = []
    tiers = {"A_early": 0, "B_timeout_contact": 0, "C_catchall": 0}
    for k in hf_ks:
        ft = feats[k]
        lc, tier = latch(ft["cmf"], ft["cmd"], None, *params)
        if lc is not None:
            tp += 1
            latches.append(lc)
            tiers[tier] += 1
    return dict(
        fpr_strict=fp_strict / len(easy_ks),
        fpr_physical=fp_phys / len(easy_ks),
        recall=tp / len(hf_ks),
        med_latch=float(np.median(latches)) if latches else None,
        p25_latch=float(np.percentile(latches, 25)) if latches else None,
        tiers=tiers,
    )


def main():
    adm = load_eps("adm15")
    base = load_eps("baseline")
    keys = sorted(adm.keys())
    easy = {k: bool(base[k]["success"]) for k in keys}
    succ = {k: bool(adm[k]["success"]) for k in keys}
    feats = {}
    for k in keys:
        fss = adm[k].get("first_succ_step")
        feats[k] = dict(
            cmf=chunk_feat(adm[k], 2),
            cmd=chunk_feat(adm[k], 8),
            fsc=(fss // ACT) if fss is not None else None,
            succ=succ[k],
        )
    n_easy = sum(easy.values())
    n_hf = sum(1 for k in keys if not easy[k] and not succ[k])
    n_easy_admfail = sum(1 for k in keys if easy[k] and not succ[k])
    print(f"easy={n_easy} hard&fail={n_hf} easy&adm15fail={n_easy_admfail} ({n_easy_admfail/n_easy:.3f})")

    grid = []
    for mc in [18, 20, 22]:
        for f_min in [6.0, 8.0, 10.0]:
            for d_max in [0.2, 0.3, 0.5]:
                for T1 in [50, 55, 60]:
                    for f_lo in [2.0, 4.0]:
                        for T2 in [80, 85, 90]:
                            grid.append((mc, f_min, d_max, T1, 10, f_lo, T2))

    rows = []
    for params in grid:
        r = evaluate(keys, feats, easy, succ, params)
        r["params"] = dict(min_chunk_idx=params[0], f_contact_min=params[1], disp_stall_max=params[2],
                           T1=params[3], Wt=params[4], f_lo=params[5], T2=params[6])
        rows.append(r)

    ok = [r for r in rows if r["fpr_strict"] < 0.10 and r["recall"] > 0.85]
    print(f"grid={len(rows)} 通过(strict FPR<10% & Recall>85%)={len(ok)}")

    def score(r):  # 先最大双裕度，再最早中位触发
        return ((0.10 - r["fpr_strict"]) + (r["recall"] - 0.85), -(r["med_latch"] or 999))
    best = max(ok, key=score) if ok else None
    if best:
        print("SELECTED:", json.dumps(best["params"], ensure_ascii=False))
        print({k: best[k] for k in ["fpr_strict", "fpr_physical", "recall", "med_latch", "p25_latch", "tiers"]})

    out = dict(
        spec="docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16 Step 1",
        detector="tiered: A(force+stall early) | B(timeout+contact) | C(catchall)",
        window=WINDOW,
        n_episodes=500, n_easy=n_easy, n_hard_fail=n_hf, n_easy_adm15_fail=n_easy_admfail,
        n_passing=len(ok),
        selected=best,
        results=rows,
    )
    with open(os.path.join(OUTDIR, "stuck_detector_calibration.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n通过组合样例（按 fpr_strict 升序前 12）:")
    for r in sorted(ok, key=lambda r: (r["fpr_strict"], r["med_latch"] or 999))[:12]:
        p = r["params"]
        print(f"  mc={p['min_chunk_idx']} f>={p['f_contact_min']} d<={p['disp_stall_max']} "
              f"T1={p['T1']} flo={p['f_lo']} T2={p['T2']}: "
              f"FPRs={r['fpr_strict']:.3f} FPRp={r['fpr_physical']:.3f} R={r['recall']:.3f} med={r['med_latch']}")


if __name__ == "__main__":
    main()

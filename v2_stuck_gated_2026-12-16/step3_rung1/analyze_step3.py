#!/usr/bin/env python3
"""Step 3 四臂对比分析（pilot 方向性快报口径，DeepSeek §3.2）。

- 配对：四臂同 ep_seed（EpisodeRNGSync 同 salt，初始状态逐位一致）；
- 统计：ep_seed 重采样配对 bootstrap，B=10000，报 Δ 点估计 + 95% CI；
  **不冒用 M3 W1 run 级 CI**；100 局对 Δsucc≈+0.06 欠功效（SE≈0.046），只做方向性结论；
- 门（执行书 §2.4/路线图表）：easy 局保留率 ≥ 92%（零出血）；Rung-1 hard 恢复率 > adm15；
- easy/hard 划分：以 baseline 臂成败为准（与封箱段定义一致）。
"""
import json, os, sys
import numpy as np

OUTDIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step3_rung1"
ARMS = ["baseline", "adm15", "rung1", "spiral"]
B = 10000
BOOT_SEED = 20261218


def load(arm):
    path = os.path.join(OUTDIR, f"step3_{arm}.jsonl")
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["ep_seed"]] = r
    return out


def boot_ci(deltas, rng, B=B):
    """配对 bootstrap：对 per-seed 差值数组重采样取均值。"""
    deltas = np.asarray(deltas, dtype=float)
    n = len(deltas)
    if n == 0:
        return (float("nan"),) * 3
    idx = rng.integers(0, n, size=(B, n))
    means = deltas[idx].mean(axis=1)
    return float(deltas.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - s) / d, (c + s) / d


def main():
    data = {a: load(a) for a in ARMS}
    common = set.intersection(*[set(d) for d in data.values()]) if all(data.values()) else set()
    print(f"per-arm n: {{{', '.join(f'{a}:{len(data[a])}' for a in ARMS)}}}; paired common: {len(common)}")
    if not common:
        print("no paired episodes yet")
        return
    seeds = sorted(common)
    succ = {a: np.array([data[a][s]["outcome"] == "success" for s in seeds], dtype=float)
            for a in ARMS}
    rng = np.random.default_rng(BOOT_SEED)

    rep = {"n_paired": len(seeds), "B": B, "boot_seed": BOOT_SEED, "arms": {}}
    print("\n== 成功率 ==")
    for a in ARMS:
        k = int(succ[a].sum())
        rep["arms"][a] = {"succ": k, "rate": round(k / len(seeds), 4)}
        print(f"  {a:9s}: {k}/{len(seeds)} = {k/len(seeds):.3f}")

    print("\n== 配对 Δsucc（Rung-1 相对各臂，键名=Q2.2 修正后 rung1_minus_*） ==")
    rep["rung1_minus"] = {}
    for b in ["adm15", "baseline", "spiral"]:
        m, lo, hi = boot_ci(succ["rung1"] - succ[b], rng)
        rep["rung1_minus"][b] = dict(d=round(m, 4), ci=[round(lo, 4), round(hi, 4)])
        print(f"  rung1 - {b:9s}: {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    easy = np.array([data["baseline"][s]["outcome"] == "success" for s in seeds])
    hard = ~easy
    rep["easy_hard"] = {"n_easy": int(easy.sum()), "n_hard": int(hard.sum())}
    print(f"\n== easy(baseline 成功 {easy.sum()}) / hard({hard.sum()}) ==")
    rep["easy_retention"] = {}
    for a in ["adm15", "rung1", "spiral"]:
        if easy.sum():
            k = float(succ[a][easy].sum())
            p, lo, hi = wilson(int(k), int(easy.sum()))
            # Q2.1：门判定用 CI 下界；n_easy 不足时明确标注
            gate = "PASS" if lo >= 0.92 else ("FAIL" if hi < 0.92 else "INDETERMINATE")
            rep["easy_retention"][a] = dict(rate=round(p, 4), ci=[round(lo, 4), round(hi, 4)],
                                            gate_ci_lower_ge_092=gate)
            print(f"  easy 保留率 {a:9s}: {p:.3f} [{lo:.3f},{hi:.3f}]  门(CI下界>=0.92): {gate}")
    rep["hard_recovery"] = {}
    for a in ARMS:
        if hard.sum():
            r = float(succ[a][hard].mean())
            rep["hard_recovery"][a] = round(r, 4)
            print(f"  hard 恢复率 {a:9s}: {r:.3f}")
    if hard.sum():
        m, lo, hi = boot_ci(succ["rung1"][hard] - succ["adm15"][hard], rng)
        rep["hard_delta_rung1_vs_adm15"] = dict(d=round(m, 4), ci=[round(lo, 4), round(hi, 4)])
        print(f"  hard: rung1 - adm15 = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n== 安全与机制 ==")
    rep["safety"] = {}
    for a in ARMS:
        fti = np.array([data[a][s]["oe_fti"] for s in seeds])
        dp_iv = np.array([data[a][s].get("dp_intervened_steps", 0) for s in seeds])
        ma_iv = np.array([data[a][s].get("macro_intervened_steps", 0) for s in seeds])
        rep["safety"][a] = {"oe_fti_median": round(float(np.median(fti)), 3),
                            "oe_fti_p90": round(float(np.percentile(fti, 90)), 3),
                            "dp_intervened_median": float(np.median(dp_iv)),
                            "macro_intervened_median": float(np.median(ma_iv))}
        print(f"  {a:9s}: oe_fti med={np.median(fti):.2f} p90={np.percentile(fti,90):.2f} "
              f"dp_iv_med={np.median(dp_iv):.0f} macro_iv_med={np.median(ma_iv):.0f}")
    print("\n== 门控旁观/主动锁存分布（Q2.3：四臂全报） ==")
    rep["gating"] = {}
    for a in ARMS:
        latched = [data[a][s] for s in seeds if data[a][s]["latch_chunk"] is not None]
        tiers = {}
        for r in latched:
            tiers[r["latch_tier"]] = tiers.get(r["latch_tier"], 0) + 1
        n_rec = sum(1 for r in latched if r["outcome"] == "success")
        rep["gating"][a] = {"n_latched": len(latched), "tiers": tiers,
                            "success_despite_or_after_latch": n_rec,
                            "mode": "observational" if a in ("baseline", "adm15") else "active"}
        print(f"  {a:9s}: latched {len(latched)} tiers={tiers} succ={n_rec}")
        if a == "rung1":
            brk = sum(1 for r in latched if r["breaker_fired"])
            mac = sum(1 for r in latched if r["macro_used"])
            rep["gating"][a]["breaker_fired"] = brk
            rep["gating"][a]["macro_used"] = mac
            print(f"       熔断 {brk} 次, 宏兜底 {mac} 次")
    # easy 局被锁存且最终失败（最差象限计数，DeepSeek §2(b)）
    worst = {}
    for a in ["rung1", "spiral"]:
        worst[a] = sum(1 for i, s in enumerate(seeds) if easy[i]
                       and data[a][s]["latch_chunk"] is not None
                       and data[a][s]["outcome"] == "fail")
    rep["worst_quadrant_easy_latched_fail"] = worst
    print(f"  最差象限(easy∩锁存∩fail): {worst}")

    path = os.path.join(OUTDIR, "step3_analysis.json")
    with open(path, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("\n->", path)


if __name__ == "__main__":
    main()

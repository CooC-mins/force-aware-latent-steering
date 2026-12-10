#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_m2_pilot.py — M2 pilot 六臂配对分析与 D3 放量门判定（预注册 §3.7）。

输入（全部 +10mm、policy_seed=1、salt=m1_phase0_v1、eval seeds 80100–80199、100×4 无早停）：
  eval/episodes_steer_comply.jsonl      (M2 训练臂, 31D+adm15)
  eval/episodes_blind_steer.jsonl       (M2 训练臂, 23D)
  eval/episodes_s1_baseline.jsonl       (run_phase0_gate.py)
  eval/episodes_s1_stop21.jsonl
  eval/episodes_s1_damp21.jsonl
  eval/episodes_s1_adm15.jsonl          (Comply15)

D3 放量门（点估计判定；CI 全报但不改判）：
  ① Δsuccess(SC−Comply15) ≥ +0.05
  ② success(SC) > success(Stop21)（严格大于）
  ③ Δsuccess(SC−Baseline) ≥ −0.05
  ④ Δoe_ms_peak(SC−Baseline) ≤ 0 且 Δoe_fti(SC−Baseline) ≤ 0（配对均值）
  ⑤ 同 ④ vs Blind
  ⑥ 完整性：6×100 唯一 ep_seed 全覆盖/无重复；salt/协议字段一致；ckpt sha 一致；
     训练 summary dp_hash 前后一致；无缺失字段。

终点状态：pass_expansion_candidate / fail / engineering_invalid（⑥ 失败）。
禁止：跨种子集 Oracle—在线差距；按测试表现选 checkpoint；CI 改判。
"""
import os, sys, json, math, hashlib
import numpy as np

M2DIR = "m2_steer_comply_2026-12-09"
EVAL = os.path.join(M2DIR, "eval")
SEEDS = list(range(80100, 80200))
ARMS = ["baseline", "stop21", "damp21", "adm15", "blind_steer", "steer_comply"]
FILES = {
    "baseline": "episodes_s1_baseline.jsonl",
    "stop21": "episodes_s1_stop21.jsonl",
    "damp21": "episodes_s1_damp21.jsonl",
    "adm15": "episodes_s1_adm15.jsonl",
    "blind_steer": "episodes_blind_steer.jsonl",
    "steer_comply": "episodes_steer_comply.jsonl",
}
BOOT = 10000
RNG = np.random.default_rng(20261209)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def load_arm(arm):
    path = os.path.join(EVAL, FILES[arm])
    recs = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            es = r["ep_seed"]
            assert es not in recs, f"{arm}: duplicate ep_seed {es}"
            recs[es] = r
    return recs, path


def paired_boot_ci(d):
    """配对 bootstrap percentile 95% CI（对 episode 重采样）。"""
    d = np.asarray(d, dtype=float)
    n = len(d)
    idx = RNG.integers(0, n, size=(BOOT, n))
    ms = d[idx].mean(axis=1)
    return float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def main():
    data, paths, integrity = {}, {}, []
    ok6 = True
    for arm in ARMS:
        recs, path = load_arm(arm)
        data[arm] = recs
        paths[arm] = path
        seeds = sorted(recs.keys())
        cov = seeds == SEEDS
        integrity.append({"arm": arm, "n": len(recs), "unique": len(set(seeds)),
                          "coverage_exact": bool(cov)})
        ok6 &= cov and len(recs) == 100

    # 协议字段一致性（salt / policy_seed）
    for arm in ARMS:
        for es, r in data[arm].items():
            if r.get("salt") != "m1_phase0_v1":
                integrity.append({"arm": arm, "ep_seed": es, "salt_mismatch": r.get("salt")})
                ok6 = False

    # ckpt / dp_hash 一致性
    ck_hashes = {}
    for arm in ["steer_comply", "blind_steer"]:
        hs = {r["ckpt_final_sha256"] for r in data[arm].values()}
        ck_hashes[arm] = sorted(hs)
        if len(hs) != 1:
            ok6 = False
            integrity.append({"arm": arm, "ckpt_hash_inconsistent": sorted(hs)})
    dp_ok = {}
    for arm in ["steer_comply", "blind_steer"]:
        sp = os.path.join(M2DIR, f"train_summary_{arm}.json")
        s = json.load(open(sp))
        dp_ok[arm] = (s["dp_hash_before"] == s["dp_hash_after"])
        ok6 &= dp_ok[arm]

    # 必填字段
    NEED = ["success", "oe_fti", "oe_ms_peak", "intervention_steps"]
    for arm in ARMS:
        for es, r in data[arm].items():
            if any(k not in r for k in NEED):
                ok6 = False
                integrity.append({"arm": arm, "ep_seed": es, "missing_fields": True})

    # ---- 原值统计 ----
    raw = {}
    for arm in ARMS:
        succ = np.array([float(data[arm][es]["success"]) for es in SEEDS])
        fti = np.array([data[arm][es]["oe_fti"] for es in SEEDS])
        peak = np.array([data[arm][es]["oe_ms_peak"] for es in SEEDS])
        iv = np.array([float(data[arm][es]["intervention_episode"]
                             if "intervention_episode" in data[arm][es]
                             else data[arm][es]["intervention_steps"] > 0) for es in SEEDS])
        raw[arm] = {
            "success": round(float(succ.mean()), 4),
            "success_ci": [round(x, 4) for x in paired_boot_ci(succ)],
            "oe_fti_mean": round(float(fti.mean()), 3),
            "oe_fti_median": round(float(np.median(fti)), 3),
            "oe_ms_peak_mean": round(float(peak.mean()), 3),
            "oe_ms_peak_p95": round(float(np.percentile(peak, 95)), 3),
            "intervention_episode_rate": round(float(iv.mean()), 4),
        }

    # ---- 配对 Δ（对齐 ep_seed）----
    def pair(metric, a, b):
        va = np.array([float(data[a][es][metric]) for es in SEEDS])
        vb = np.array([float(data[b][es][metric]) for es in SEEDS])
        return va - vb

    pairs = {}
    for cmp_arm, ref in [("steer_comply", "adm15"), ("steer_comply", "stop21"),
                         ("steer_comply", "baseline"), ("steer_comply", "blind_steer")]:
        d_succ = pair("success", cmp_arm, ref)
        key = f"{cmp_arm}_minus_{ref}"
        entry = {"d_success": round(float(d_succ.mean()), 4),
                 "d_success_ci": [round(x, 4) for x in paired_boot_ci(d_succ)]}
        # 转移矩阵（success）：n_ij, i=cmp, j=ref
        sa = np.array([bool(data[cmp_arm][es]["success"]) for es in SEEDS])
        sb = np.array([bool(data[ref][es]["success"]) for es in SEEDS])
        entry["transition"] = {
            "n11_win_win": int((sa & sb).sum()), "n10_win_lose": int((sa & ~sb).sum()),
            "n01_lose_win": int((~sa & sb).sum()), "n00_lose_lose": int((~sa & ~sb).sum())}
        if ref in ("baseline", "blind_steer"):
            d_fti = pair("oe_fti", cmp_arm, ref)
            d_peak = pair("oe_ms_peak", cmp_arm, ref)
            entry["d_oe_fti_mean"] = round(float(d_fti.mean()), 4)
            entry["d_oe_fti_ci"] = [round(x, 4) for x in paired_boot_ci(d_fti)]
            entry["d_oe_ms_peak_mean"] = round(float(d_peak.mean()), 4)
            entry["d_oe_ms_peak_ci"] = [round(x, 4) for x in paired_boot_ci(d_peak)]
        pairs[key] = entry

    # ---- D3 门（点估计）----
    sc = raw["steer_comply"]
    g1 = pairs["steer_comply_minus_adm15"]["d_success"] >= 0.05
    g2 = sc["success"] > raw["stop21"]["success"]
    g3 = pairs["steer_comply_minus_baseline"]["d_success"] >= -0.05
    g4 = (pairs["steer_comply_minus_baseline"]["d_oe_ms_peak_mean"] <= 0 and
          pairs["steer_comply_minus_baseline"]["d_oe_fti_mean"] <= 0)
    g5 = (pairs["steer_comply_minus_blind_steer"]["d_oe_ms_peak_mean"] <= 0 and
          pairs["steer_comply_minus_blind_steer"]["d_oe_fti_mean"] <= 0)
    g6 = bool(ok6)
    gates = {"g1_succ_sc_minus_comply15_>=+0.05": bool(g1),
             "g2_succ_sc_>_stop21": bool(g2),
             "g3_succ_sc_minus_baseline_>=-0.05": bool(g3),
             "g4_oe_vs_baseline_<=0": bool(g4),
             "g5_oe_vs_blind_<=0": bool(g5),
             "g6_integrity": g6}
    if not g6:
        verdict = "engineering_invalid"
    elif all([g1, g2, g3, g4, g5]):
        verdict = "pass_expansion_candidate"
    else:
        verdict = "fail"

    report = {
        "created": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "eval_seeds": [80100, 80199], "n_per_arm": 100, "offset": "+10mm",
        "protocol": {"policy_seed": 1, "salt": "m1_phase0_v1", "chunks": 100, "act": 4,
                     "no_early_stop": True},
        "file_sha256": {arm: sha256_file(paths[arm]) for arm in ARMS},
        "ckpt_final_sha256": ck_hashes, "dp_hash_frozen": dp_ok,
        "integrity": integrity,
        "raw": raw, "paired": pairs, "gates": gates, "verdict": verdict,
        "notes": ["点估计判定，CI 全报不改判；100 eval seeds ≠ 100 次独立训练，"
                  "pilot 结论限于当前训练 run；禁止跨种子集 Oracle—在线差距。"],
    }
    out = os.path.join(EVAL, "analysis_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== M2 pilot D3 ===")
    for arm in ARMS:
        r = raw[arm]
        print(f"{arm:14s} succ={r['success']:.3f}  oe_fti={r['oe_fti_mean']:.1f}  "
              f"oe_ms_peak={r['oe_ms_peak_mean']:.2f}  I>0={r['intervention_episode_rate']:.2f}")
    for k, v in pairs.items():
        print(f"{k}: d_succ={v['d_success']:+.4f} CI{v['d_success_ci']}"
              + (f"  d_fti={v.get('d_oe_fti_mean'):+.2f}  d_peak={v.get('d_oe_ms_peak_mean'):+.3f}"
                 if "d_oe_fti_mean" in v else ""))
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"VERDICT: {verdict}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

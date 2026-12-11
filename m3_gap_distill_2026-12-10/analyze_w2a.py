#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_w2a.py — M3 W2a：Oracle—在线 selection gap 度量（描述性，无门；预注册 §3+Am#2）。

输入：w2/online_hard_ps1.jsonl（SC 在线，21 ps=1 困难种子）+ oracle tries_10mm_2p0.jsonl。
Oracle w0/w_ci 由 try_seed 确定性重建（torch cuda 流，与 sample_w 同路径）。
指标（先冻结后计算）：
  M1 在线 SC 在 21 困难种子的成功率（vs Oracle r=2.0 @32 tries 恢复率 19/21）；
  M2 在线 chunk0 w 范数分布 vs oracle w0 范数（≡2.0）；
  M3 cosine(在线 w0, 该种子首个成功 try 的 w0*) 逐种子值与分位数；
  M4 对照：cosine(在线 w0, 同种子失败 tries 的 w0) 中位数；
  M5 逐维符号一致率（在线 w0 vs w0*）。
"""
import os, json, hashlib
import numpy as np
import torch

M3 = "m3_gap_distill_2026-12-10"
TRIES = "m1_gate_2026-12-07/oracle/tries_10mm_2p0.jsonl"
ONLINE = os.path.join(M3, "w2", "online_hard_ps1.jsonl")
SALT_BASE = "m1c_oracle_v1:10mm:2.0"


def derive_seed(policy_seed, eval_ep_seed, salt):
    raw = f"{salt}:{policy_seed}:{eval_ep_seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], byteorder="little")


def recon_w0(try_seed):
    torch.manual_seed(try_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(try_seed)
    eps = torch.randn(1, 4, 7, device="cuda")
    return (2.0 * eps / eps.norm().clamp_min(1e-12)).flatten().cpu().numpy()


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    online = {json.loads(l)["ep_seed"]: json.loads(l) for l in open(ONLINE)}
    oracle = {}
    for l in open(TRIES):
        r = json.loads(l)
        if r["policy_seed"] == 1:
            oracle.setdefault(r["ep_seed"], []).append((r["try_idx"], r["success"]))
    seeds = sorted(online.keys())
    assert sorted(oracle.keys()) == seeds, "seed set mismatch"

    m1_succ = float(np.mean([online[s]["success"] for s in seeds]))
    online_w0_norm = [float(np.linalg.norm(online[s]["w_chunks"][0])) for s in seeds]
    m3, m4, m5 = [], [], []
    per_seed = {}
    for es in seeds:
        w_on = np.asarray(online[es]["w_chunks"][0], dtype=np.float64)
        ts = sorted(oracle[es])
        succ = [t for t in ts if t[1]]
        fail = [t for t in ts if not t[1]]
        entry = {"online_succ": bool(online[es]["success"]),
                 "oracle_n_succ": len(succ)}
        if succ:
            w_star = recon_w0(derive_seed(1, es, f"{SALT_BASE}:t{succ[0][0]}"))
            c = cos(w_on, w_star)
            m3.append(c)
            m5.append(float(np.mean(np.sign(w_on) == np.sign(w_star))))
            entry["cos_w0_succ"] = round(c, 4)
        if fail:
            cs = [cos(w_on, recon_w0(derive_seed(1, es, f"{SALT_BASE}:t{fi}"))) for fi, _ in fail[:8]]
            m4.append(float(np.median(cs)))
            entry["cos_w0_fail_med"] = round(float(np.median(cs)), 4)
        per_seed[es] = entry

    rep = {
        "M1_online_sc_succ_hard21": round(m1_succ, 4),
        "oracle_recovery32_ps1": f"{sum(1 for s in seeds if any(x[1] for x in oracle[s]))}/21",
        "M2_online_w0_norm": {"mean": round(float(np.mean(online_w0_norm)), 4),
                              "min": round(float(np.min(online_w0_norm)), 4),
                              "max": round(float(np.max(online_w0_norm)), 4)},
        "M3_cos_online_vs_succ_w0": {"n": len(m3),
                                     "median": round(float(np.median(m3)), 4),
                                     "p25": round(float(np.percentile(m3, 25)), 4),
                                     "p75": round(float(np.percentile(m3, 75)), 4)},
        "M4_cos_online_vs_fail_w0_med": round(float(np.median(m4)), 4) if m4 else None,
        "M5_sign_agreement_mean": round(float(np.mean(m5)), 4) if m5 else None,
        "per_seed": {str(k): v for k, v in per_seed.items()},
    }
    out = os.path.join(M3, "w2", "w2a_gap_metrics.json")
    json.dump(rep, open(out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_seed"}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""诊断：FPR/Recall 前沿 + 失败局未触发原因分解。只读。"""
import json
import os
import numpy as np

ROOT = "/data/coding/dsrl"
PHASE0 = os.path.join(ROOT, "m1_gate_2026-12-07/phase0")
ACT = 4


def load_eps(arm):
    eps = {}
    for ps in range(1, 6):
        with open(os.path.join(PHASE0, f"episodes_s{ps}_{arm}.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                eps[(r["policy_seed"], r["ep_seed"])] = r
    return eps


def chunk_feat(rec, col):
    steps = rec["steps"]
    a = np.array([s[col] for s in steps], dtype=float)
    return a.reshape(len(a) // ACT, ACT).mean(axis=1)


adm = load_eps("adm15")
base = load_eps("baseline")
keys = sorted(adm.keys())

F = {k: chunk_feat(adm[k], 2) for k in keys}   # oe_sum_pegenv
D = {k: chunk_feat(adm[k], 8) for k in keys}   # |dp| mm
F0 = {k: chunk_feat(adm[k], 0) for k in keys}  # f_ctl_norm
easy = {k: bool(base[k]["success"]) for k in keys}
succ = {k: bool(adm[k]["success"]) for k in keys}

hard_fail = [k for k in keys if not easy[k] and not succ[k]]
easy_ks = [k for k in keys if easy[k]]
print(f"easy={len(easy_ks)} hard_fail={len(hard_fail)}")

# --- 统计特征分布：hard_fail 局在 chunk>=18 后，逐 chunk 力与位移的联合覆盖 ---
for thr_f in [4, 6, 8, 10, 12]:
    cov_f = np.mean([np.any(F[k][18:] >= thr_f) for k in hard_fail])
    cov_f_easy = np.mean([np.any(F[k][18:] >= thr_f) for k in easy_ks])
    print(f"force>= {thr_f:>4}N (chunk>=18 任意chunk): hard_fail覆盖={cov_f:.3f}  easy覆盖={cov_f_easy:.3f}")
print()
for thr_d in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
    cov_d = np.mean([np.any(D[k][18:] <= thr_d) for k in hard_fail])
    cov_d_easy = np.mean([np.any(D[k][18:] <= thr_d) for k in easy_ks])
    print(f"disp<= {thr_d:>4}mm (chunk>=18 任意chunk): hard_fail覆盖={cov_d:.3f}  easy覆盖={cov_d_easy:.3f}")
print()

# --- 联合（同一 chunk 满足 f>=8 且 d<=x），放宽 window=1 看上限 ---
for thr_d in [0.1, 0.2, 0.3, 0.5, 1.0]:
    cov = np.mean([np.any((F[k][18:] >= 8) & (D[k][18:] <= thr_d)) for k in hard_fail])
    cov_e = np.mean([np.any((F[k][18:] >= 8) & (D[k][18:] <= thr_d)) for k in easy_ks])
    print(f"f>=8 & d<={thr_d}: hard_fail={cov:.3f} easy={cov_e:.3f}")
print()

# --- 失败局里 window=3 持续高压低动的覆盖率随 force 阈值 ---
for thr_f in [4, 6, 8, 10]:
    for thr_d in [0.2, 0.5, 1.0]:
        ok = 0
        for k in hard_fail:
            f, d = F[k], D[k]
            hit = False
            for c in range(20, len(f)):
                if f[c-2:c+1].mean() >= thr_f and d[c-2:c+1].mean() <= thr_d:
                    hit = True
                    break
            ok += hit
        print(f"w3 f>={thr_f} d<={thr_d}: hard_fail recall上限={ok/len(hard_fail):.3f}")
print()

# --- easy 局：在成功前的 force>=8 且 stall 的 chunk 出现率（FPR 来源画像） ---
fp = 0
for k in easy_ks:
    f, d = F[k], D[k]
    fss = adm[k].get("first_succ_step")
    fsc = (fss // ACT) if fss is not None else 10**9
    for c in range(20, len(f)):
        if c >= fsc:
            break
        if f[c-2:c+1].mean() >= 8 and d[c-2:c+1].mean() <= 0.3:
            fp += 1
            break
print(f"easy 局 pre-success 触发(w3 f>=8 d<=0.3): {fp}/{len(easy_ks)} = {fp/len(easy_ks):.3f}")

# --- easy 局成功前高压低动出现的 chunk 分布（看是不是接触初期正常现象） ---
from collections import Counter
cnt = Counter()
for k in easy_ks:
    f, d = F[k], D[k]
    fss = adm[k].get("first_succ_step")
    fsc = (fss // ACT) if fss is not None else 10**9
    for c in range(20, min(fsc, len(f))):
        if f[c-2:c+1].mean() >= 8 and d[c-2:c+1].mean() <= 0.3:
            cnt[c // 10 * 10] += 1
            break
print("easy FP 触发 chunk 十分位分布:", dict(sorted(cnt.items())))

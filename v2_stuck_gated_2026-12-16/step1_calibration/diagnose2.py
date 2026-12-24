#!/usr/bin/env python
"""诊断2：intervention 率 / 成功时刻分布 / 接触覆盖，为三件套检测器设计提供依据。只读。"""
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
    a = np.array([s[col] for s in rec["steps"]], dtype=float)
    return a.reshape(len(a) // ACT, ACT).mean(axis=1)


adm = load_eps("adm15")
base = load_eps("baseline")
keys = sorted(adm.keys())
easy = {k: bool(base[k]["success"]) for k in keys}
succ = {k: bool(adm[k]["success"]) for k in keys}
hard_fail = [k for k in keys if not easy[k] and not succ[k]]
easy_ks = [k for k in keys if easy[k]]

F = {k: chunk_feat(adm[k], 2) for k in keys}
D = {k: chunk_feat(adm[k], 8) for k in keys}
IV = {k: chunk_feat(adm[k], 5) for k in keys}   # intervention 比例/chunk

# 1) easy 局首次成功 chunk 分布
fsc_easy = [adm[k]["first_succ_step"] // ACT for k in easy_ks if adm[k].get("first_succ_step") is not None]
fsc_easy = np.array(fsc_easy)
print(f"easy 局中 adm15 成功 {len(fsc_easy)}/{len(easy_ks)}; 首次成功 chunk 分位数:")
for q in [50, 75, 90, 95, 99, 100]:
    print(f"  p{q}: chunk {np.percentile(fsc_easy, q):.0f}")

# 2) hard_fail 局接触覆盖（任意 chunk f>=2/4/8）
for tf in [2, 4, 8]:
    cov = np.mean([np.any(F[k][18:] >= tf) for k in hard_fail])
    print(f"hard_fail 任意chunk(chunk>=18) f>={tf}: {cov:.3f}")

# 3) intervention 率区分度：chunk>=18 后 w3 平均 iv_rate>=x 且 f>=4 的覆盖率
for iv in [0.1, 0.3, 0.5, 0.7]:
    ok_h = ok_e = 0
    for k in hard_fail:
        ivf, f = IV[k], F[k]
        if any(ivf[c-2:c+1].mean() >= iv and f[c-2:c+1].mean() >= 4 for c in range(20, len(f))):
            ok_h += 1
    for k in easy_ks:
        ivf, f = IV[k], F[k]
        fss = adm[k].get("first_succ_step")
        fsc = (fss // ACT) if fss is not None else 10**9
        if any(ivf[c-2:c+1].mean() >= iv and f[c-2:c+1].mean() >= 4 for c in range(20, min(fsc, len(f)))):
            ok_e += 1
    print(f"w3 iv>={iv} & f>=4: hard_fail={ok_h/len(hard_fail):.3f}  easy_pre_succ={ok_e/len(easy_ks):.3f}")

# 4) 组合草案评估：主触发(f>=fm & d<=dm, w3) ∪ 超时兜底(c>=T 且 近3chunk 有接触 f>=flo)
def eval_combo(fm, dm, T, flo):
    fp = 0
    for k in easy_ks:
        f, d = F[k], D[k]
        fss = adm[k].get("first_succ_step")
        fsc = (fss // ACT) if fss is not None else 10**9
        hit = False
        for c in range(20, min(fsc, len(f))):
            if f[c-2:c+1].mean() >= fm and d[c-2:c+1].mean() <= dm:
                hit = True
                break
            if c >= T and f[c-2:c+1].max() >= flo:
                hit = True
                break
        fp += hit
    tp = 0
    latches = []
    for k in hard_fail:
        f, d = F[k], D[k]
        lc = None
        for c in range(20, len(f)):
            if f[c-2:c+1].mean() >= fm and d[c-2:c+1].mean() <= dm:
                lc = c
                break
            if c >= T and f[c-2:c+1].max() >= flo:
                lc = c
                break
        if lc is not None:
            tp += 1
            latches.append(lc)
    return fp / len(easy_ks), tp / len(hard_fail), (float(np.median(latches)) if latches else None)

print("\n组合草案 (fm, dm, T, flo) -> FPR_pre / Recall / medLatch:")
for fm, dm in [(8, 0.2), (8, 0.3), (6, 0.3), (10, 0.2)]:
    for T in [40, 50, 60, 70]:
        for flo in [2, 4]:
            fpr, rec, med = eval_combo(fm, dm, T, flo)
            flag = " <<< PASS" if fpr < 0.10 and rec > 0.85 else ""
            print(f"  fm={fm} dm={dm} T={T} flo={flo}: FPR={fpr:.3f} Recall={rec:.3f} medLatch={med}{flag}")

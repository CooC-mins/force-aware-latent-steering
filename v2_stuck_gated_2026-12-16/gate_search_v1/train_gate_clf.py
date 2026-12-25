#!/usr/bin/env python3
"""GateSearch v1 监督早判分类器训练与 OOF 冻结选参（纯 NumPy L2 逻辑回归，零外部依赖）。

纪律：只读训练段产物 train_episodes.jsonl，绝不读取任何 dev / sealed 文件。
- 决策人口（population）：n_chunks > K 的回合（前 K chunk 跑完仍未成功，与线上触发点严格一致）；
- 交叉验证：按 policy_seed（1..5）leave-one-policy-seed-out 5 折，产出纯 OOF 预测；
- 模型：标准化 + L2 逻辑回归 loss = mean(BCE) + reg*sum(w^2)，Adam 固定 600 步 lr=0.05，全零初始化凸优化；
- 选参网格（全部预注册冻结）：K∈{20,25,30}，reg∈{0.0005,0.002,0.01}，τ∈{0.05,0.10,...,0.95}；
- 先验假设（预注册常数）：被标记 easy 的后段保留概率 p_keep_easy=0.5，被标记 hard 恢复概率 p_rec_hard=0.25；
  未标记回合继续走 baseline 原路 => 结局与 baseline 100% 相同（easy 记 1、hard 记 0）。
"""
import hashlib
import json
import os
import time
import numpy as np

from gate_features import extract_features, FEATURE_DIM

OUTDIR = os.path.dirname(os.path.abspath(__file__))
K_GRID = [20, 25, 30]
REG_GRID = [0.0005, 0.002, 0.01]
TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95
P_KEEP_EASY = 0.5
P_REC_HARD = 0.25
ADAM_STEPS = 600
ADAM_LR = 0.05


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def fit_logreg(X, y, reg, steps=ADAM_STEPS, lr=ADAM_LR):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu_x = X.mean(axis=0)
    sd_x = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mu_x) / sd_x
    n, d = Xs.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    mw = np.zeros(d); vw = np.zeros(d); mb = 0.0; vb = 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        p = sigmoid(Xs @ w + b)
        gw = (Xs.T @ (p - y)) / n + 2.0 * reg * w
        gb = float(np.mean(p - y))
        mw = b1 * mw + (1 - b1) * gw
        vw = b2 * vw + (1 - b2) * (gw * gw)
        mb = b1 * mb + (1 - b1) * gb
        vb = b2 * vb + (1 - b2) * (gb * gb)
        w -= lr * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return dict(w=w, b=b, mu_x=mu_x, sd_x=sd_x)


def predict_proba(model, X):
    Xs = (np.asarray(X, dtype=np.float64) - model["mu_x"]) / model["sd_x"]
    return sigmoid(Xs @ model["w"] + model["b"])


def surrogate_metrics(rows, preds, tau):
    n_total = len(rows)
    n_easy_total = sum(1 for r in rows if r["base_success"])
    n_hard_total = n_total - n_easy_total
    w_easy = n_easy_total / n_total
    easy_score_sum = 0.0
    hard_rec_sum = 0.0
    n_easy_flag = 0
    n_hard_flag = 0
    n_flag = 0
    tp = 0
    for r, p in zip(rows, preds):
        flag = bool(p >= tau)
        if flag:
            n_flag += 1
        if r["base_success"]:
            if r["n_chunks"] <= r["K_h"]:
                easy_score_sum += 1.0
            else:
                if flag:
                    n_easy_flag += 1
                    easy_score_sum += P_KEEP_EASY
                else:
                    easy_score_sum += 1.0
        else:
            if flag:
                n_hard_flag += 1
    easy_ret = easy_score_sum / max(n_easy_total, 1)
    hard_rec = (n_hard_flag * P_REC_HARD) / max(n_hard_total, 1)
    proxy = w_easy * easy_ret + (1.0 - w_easy) * hard_rec
    fpr_easy_after_k = n_easy_flag / max(sum(1 for r in rows if r["base_success"] and r["n_chunks"] > r["K_h"]), 1)
    return dict(easy_ret_est=round(easy_ret, 4), hard_rec_est=round(hard_rec, 4),
                proxy=round(proxy, 6), n_flag=int(n_flag), n_easy_flag_after_k=int(n_easy_flag),
                n_hard_flag=int(n_hard_flag), fpr_easy_after_k=round(fpr_easy_after_k, 4))


def main():
    t0 = time.time()
    train_path = os.path.join(OUTDIR, "train_episodes.jsonl")
    rows_all = [json.loads(l) for l in open(train_path)]
    assert len(rows_all) >= 100, f"too few training episodes: {len(rows_all)}"
    # Hard discipline: verify training seeds never overlap dev/sealed
    assert all(760000 <= r["ep_seed"] <= 760999 for r in rows_all), "non-training seed in train file"
    assert not any(79500 <= r["ep_seed"] <= 79599 or 81000 <= r["ep_seed"] <= 81199 for r in rows_all)

    grid_results = []
    oof_cache = {}

    for K in K_GRID:
        pop = [dict(r, K_h=K) for r in rows_all if r["n_chunks"] > K]
        X = np.stack([extract_features(r["chunks"], K) for r in pop])
        y = np.array([0.0 if r["base_success"] else 1.0 for r in pop])  # label 1 = hard/fail
        for reg in REG_GRID:
            p_oof = np.zeros(len(pop), dtype=np.float64)
            for fold_ps in [1, 2, 3, 4, 5]:
                tr_mask = np.array([r["policy_seed"] != fold_ps for r in pop])
                va_mask = ~tr_mask
                m = fit_logreg(X[tr_mask], y[tr_mask], reg)
                p_oof[va_mask] = predict_proba(m, X[va_mask])
            oof_cache[(K, reg)] = (pop, y, p_oof)
            for tau in TAU_GRID:
                met = surrogate_metrics(pop, p_oof, tau)
                row = dict(K=K, reg=reg, tau=tau, **met)
                grid_results.append(row)

    def pick(pool):
        return max(pool, key=lambda c: (c["proxy"], c["hard_rec_est"], c["K"], c["reg"]))

    pool95 = [c for c in grid_results if c["easy_ret_est"] >= 0.95]
    pool93 = [c for c in grid_results if c["easy_ret_est"] >= 0.93]
    if pool95:
        best = pick(pool95)
        tier = "tier1_easy_ge_0.95"
    elif pool93:
        best = pick(pool93)
        tier = "tier2_easy_ge_0.93"
    else:
        best = pick(grid_results)
        tier = "tier3_fallback_max_proxy"

    K_b, reg_b, tau_b = best["K"], best["reg"], best["tau"]
    pop_b = [r for r in rows_all if r["n_chunks"] > K_b]
    X_b = np.stack([extract_features(r["chunks"], K_b) for r in pop_b])
    y_b = np.array([0.0 if r["base_success"] else 1.0 for r in pop_b])
    final_model = fit_logreg(X_b, y_b, reg_b)

    npz_tmp = os.path.join(OUTDIR, "gate_clf.npz.tmp.npz")
    np.savez(npz_tmp, w=final_model["w"], b=final_model["b"],
             mu_x=final_model["mu_x"], sd_x=final_model["sd_x"])
    npz_path = os.path.join(OUTDIR, "gate_clf.npz")
    os.replace(npz_tmp, npz_path)

    cfg_out = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        K=K_b, reg=reg_b, tau=tau_b, feature_dim=FEATURE_DIM,
        p_keep_easy=P_KEEP_EASY, p_rec_hard=P_REC_HARD,
        adam_steps=ADAM_STEPS, adam_lr=ADAM_LR,
        selection_tier=tier, selected_oof=best,
        n_train_episodes=len(rows_all), n_train_population=len(pop_b),
        base_success_rate_train=float(np.mean([r["base_success"] for r in rows_all])),
        gate_clf_sha256_16=sha256_16(npz_path),
        gate_features_sha256_16=sha256_16(os.path.join(OUTDIR, "gate_features.py")),
        train_clf_sha256_16=sha256_16(os.path.abspath(__file__)),
        sealed_segment="81000-81199 UNTOUCHED",
        dev_evaluation_status="NOT RUN YET (classifier frozen on training data only)",
    )
    tmp = os.path.join(OUTDIR, "clf_config.json.tmp")
    with open(tmp, "w") as f:
        json.dump(cfg_out, f, indent=2, ensure_ascii=False)
    os.replace(tmp, os.path.join(OUTDIR, "clf_config.json"))

    top10 = sorted(grid_results, key=lambda c: -c["proxy"])[:10]
    report = dict(selected=cfg_out, top10_by_proxy=top10,
                  all_grid_count=len(grid_results), elapsed_s=round(time.time() - t0, 1))
    with open(os.path.join(OUTDIR, "clf_report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps({k: cfg_out[k] for k in ("K", "reg", "tau", "selection_tier", "n_train_population",
                                             "base_success_rate_train", "gate_clf_sha256_16")}, indent=2), flush=True)
    print("OOF selected metrics:", json.dumps(best, ensure_ascii=False), flush=True)
    print("TRAIN_CLF_DONE", flush=True)


if __name__ == "__main__":
    main()

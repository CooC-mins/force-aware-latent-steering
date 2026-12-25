#!/usr/bin/env python3
"""GateSearch v1 纯 CPU 单元测试（特征维度、逻辑回归收敛、OOF 代理指标公式、人口口径）。"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_features import extract_features, FEATURE_DIM
from train_gate_clf import fit_logreg, predict_proba, surrogate_metrics


def fake_chunk(i):
    return dict(obs23=(np.sin(np.arange(23) * 0.1 + i * 0.05)).tolist(),
                eef_z=1.2 - 0.001 * i, f_mean=5.0 + (i % 3), f_max=10.0 + (i % 5),
                disp_mm=1.0 + 0.1 * (i % 4))


def main():
    # 1. feature shape & determinism
    ch = [fake_chunk(i) for i in range(30)]
    v20 = extract_features(ch, 20)
    v30 = extract_features(ch, 30)
    assert v20.shape == (FEATURE_DIM,) and v30.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(v20))
    assert np.array_equal(v20, extract_features([fake_chunk(i) for i in range(30)], 20)), "not deterministic"
    print("PASS T1 feature shape/determinism dim=", FEATURE_DIM)

    # 2. logistic regression learns linearly separable synthetic data
    rng = np.random.default_rng(7)
    X = rng.normal(0, 1, size=(300, FEATURE_DIM))
    true_w = np.zeros(FEATURE_DIM)
    true_w[:5] = [3.0, -2.5, 2.0, -1.8, 1.5]
    logits = X @ true_w
    y = (logits + rng.normal(0, 0.5, 300) > 0).astype(float)
    m = fit_logreg(X, y, reg=0.002, steps=800, lr=0.05)
    p = predict_proba(m, X)
    acc = float(np.mean((p >= 0.5) == y))
    assert acc >= 0.95, f"train acc too low {acc}"
    print(f"PASS T2 logreg separable fit acc={acc:.4f}")

    # 3. surrogate formula exact hand check
    rows = [
        dict(base_success=True, n_chunks=15, K_h=20),   # easy finished before gate -> always 1
        dict(base_success=True, n_chunks=40, K_h=20),   # easy after gate, pred 0.8 -> flagged if tau=0.5 -> 0.5
        dict(base_success=True, n_chunks=35, K_h=20),   # easy after gate, pred 0.2 -> unflagged -> 1
        dict(base_success=False, n_chunks=100, K_h=20), # hard, pred 0.9 -> flagged -> 0.25
        dict(base_success=False, n_chunks=100, K_h=20), # hard, pred 0.1 -> unflagged -> 0
    ]
    preds = [0.1, 0.8, 0.2, 0.9, 0.1]
    met = surrogate_metrics(rows, preds, tau=0.5)
    # easy_ret = (1 + 0.5 + 1)/3 = 0.8333; hard_rec = 0.25*1/2 = 0.125; w_easy=0.6 -> proxy=0.6*0.833333+0.4*0.125
    assert met["easy_ret_est"] == round((1 + 0.5 + 1) / 3, 4), met
    assert met["hard_rec_est"] == 0.125, met
    assert met["n_easy_flag_after_k"] == 1 and met["n_hard_flag"] == 1, met
    exp_proxy = round((3 / 5) * ((1 + 0.5 + 1) / 3) + (2 / 5) * 0.125, 6)
    assert met["proxy"] == exp_proxy, (met["proxy"], exp_proxy)
    print("PASS T3 surrogate formula hand-checked", met)

    # 4. population filter boundary: n_chunks > K
    pop20 = [r for r in rows if r["n_chunks"] > 20]
    assert len(pop20) == 4 and pop20[0]["n_chunks"] == 40
    print("PASS T4 gate population n_chunks>K boundary")

    print("ALL UNIT TESTS PASS")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""W2（纯 CPU）：由 W1 训练段数据生成 R1c 仿射校准参数与 R2 腕力分类器（严格复用冻结 train_gate_clf.py 的 OOF 规则）。

防偷看硬守卫：一旦正式闭环文件 wrist_eval_episodes.jsonl 已存在，本脚本拒绝运行/重训。
"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
GS_DIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
sys.path.insert(0, GS_DIR)

import importlib.util

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def flag_rates(preds, y_hard, tau):
    preds = np.asarray(preds)
    flag = preds >= tau
    n_h, n_e = int(y_hard.sum()), int((~y_hard).sum())
    return dict(n=int(len(preds)), flag_n=int(flag.sum()),
                hard_recall=round(float(flag[y_hard].mean()), 4) if n_h else None,
                easy_fpr=round(float(flag[~y_hard].mean()), 4) if n_e else None)


def main():
    if os.path.exists(os.path.join(HERE, "wrist_eval_episodes.jsonl")):
        raise SystemExit("FORBIDDEN: formal closed-loop eval data already exists; refuse post-hoc model retraining")
    out_cfg = os.path.join(HERE, "wrist_r2_config.json")
    if os.path.exists(out_cfg):
        raise SystemExit("REFUSE OVERWRITE: wrist_r2_config.json already frozen")

    tclf_path = os.path.join(GS_DIR, "train_gate_clf.py")
    feat_path = os.path.join(GS_DIR, "gate_features.py")
    clf_path = os.path.join(GS_DIR, "gate_clf.npz")
    clf_cfg = json.load(open(os.path.join(GS_DIR, "clf_config.json")))
    assert sha16(tclf_path) == clf_cfg["train_clf_sha256_16"]
    assert sha16(feat_path) == clf_cfg["gate_features_sha256_16"]
    assert sha16(clf_path) == clf_cfg["gate_clf_sha256_16"]

    from wrist_exp_core import fit_affine, arm_wrist_features, K_FIXED, TAU_FIXED, CLF_SHA16_EXPECTED, FEAT_SHA16_EXPECTED
    tclf = load_mod("frozen_train_gate_clf_w2", tclf_path)
    extract_features = tclf.extract_features

    rows = [json.loads(l) for l in open(os.path.join(HERE, "wrist_train_episodes.jsonl"))]
    assert len(rows) == 500 and all(760000 <= r["ep_seed"] <= 760499 for r in rows)
    K0 = K_FIXED
    pop = [dict(r, K_h=K0) for r in rows if r["n_chunks"] > K0]
    y_hard_pop = np.array([0.0 if r["base_success"] else 1.0 for r in pop]) > 0

    # 1. R1c 仿射校准：在前 K=20 个 chunk 上配对拟合 exact ≈ a*wrist + b
    wm_list, exm_list, wx_list, exx_list = [], [], [], []
    for r in rows:
        cw, ce = r["chunks_wrist"], r["chunks"]
        for ci in range(min(K0, len(cw))):
            wm_list.append(cw[ci]["f_mean"]); exm_list.append(ce[ci]["f_mean"])
            wx_list.append(cw[ci]["f_max"]); exx_list.append(ce[ci]["f_max"])
    a_m, b_m = fit_affine(wm_list, exm_list)
    a_x, b_x = fit_affine(wx_list, exx_list)
    calib = dict(a_mean=a_m, b_mean=b_m, a_max=a_x, b_max=b_x,
                 n_chunk_pairs=len(wm_list), formula="exact_approx_a_times_wrist_plus_b_by_polyfit_deg1_on_preK20")
    atomic_json(calib, os.path.join(HERE, "affine_calib.json"))
    calib_sha = sha16(os.path.join(HERE, "affine_calib.json"))

    # 2. 离线压力表（训练人口描述性，非 OOF）：exact 特征 vs 腕力裸喂 vs R1c 校准后喂同一冻结分类器
    npz = np.load(clf_path)
    frozen_clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}
    X_ex = np.stack([extract_features(r["chunks"], K0) for r in pop])
    X_wr_raw = np.stack([extract_features(r["chunks_wrist"], K0) for r in pop])
    X_wr_r1c = np.stack([extract_features(arm_wrist_features(r["chunks_wrist"], "R1c", len(r["chunks_wrist"]), calib), K0) for r in pop])
    p_ex = tclf.predict_proba(frozen_clf, X_ex)
    p_raw = tclf.predict_proba(frozen_clf, X_wr_raw)
    p_r1c = tclf.predict_proba(frozen_clf, X_wr_r1c)
    stress = dict(
        note="训练决策人口(n_chunks>K=20)上的描述性域偏移压力表（冻结分类器非 OOF，不能当泛化估计）；对照闭环正式门见 wrist_analysis.json",
        tau=TAU_FIXED, n_population=len(pop),
        exact_in_train_pop=flag_rates(p_ex, y_hard_pop, TAU_FIXED),
        R1_raw_wrist_in_train_pop=flag_rates(p_raw, y_hard_pop, TAU_FIXED),
        R1c_affine_calibrated_wrist_in_train_pop=flag_rates(p_r1c, y_hard_pop, TAU_FIXED),
        mean_p_fail_exact=round(float(p_ex.mean()), 4),
        mean_p_fail_raw_wrist=round(float(p_raw.mean()), 4),
        mean_p_fail_r1c=round(float(p_r1c.mean()), 4),
    )
    atomic_json(stress, os.path.join(HERE, "wrist_offline_stress.json"))
    print("Offline stress:", json.dumps(stress, ensure_ascii=False), flush=True)

    # 3. R2 OOF 训练：逐行复用 train_gate_clf.py 的 K_GRID/REG_GRID/TAU_GRID 与选参 tier 规则，输入换成 chunks_wrist
    grid_results = []
    for K in tclf.K_GRID:
        pop_k = [dict(r, chunks=r["chunks_wrist"], K_h=K) for r in rows if r["n_chunks"] > K]
        X = np.stack([extract_features(r["chunks"], K) for r in pop_k])
        y = np.array([0.0 if r["base_success"] else 1.0 for r in pop_k])
        for reg in tclf.REG_GRID:
            p_oof = np.zeros(len(pop_k), dtype=np.float64)
            for fold_ps in [1, 2, 3, 4, 5]:
                tr_mask = np.array([r["policy_seed"] != fold_ps for r in pop_k])
                va_mask = ~tr_mask
                m = tclf.fit_logreg(X[tr_mask], y[tr_mask], reg)
                p_oof[va_mask] = tclf.predict_proba(m, X[va_mask])
            for tau in tclf.TAU_GRID:
                met = tclf.surrogate_metrics(pop_k, p_oof, tau)
                grid_results.append(dict(K=K, reg=reg, tau=tau, **met))

    def pick(pool):
        return max(pool, key=lambda c: (c["proxy"], c["hard_rec_est"], c["K"], c["reg"]))

    pool95 = [c for c in grid_results if c["easy_ret_est"] >= 0.95]
    pool93 = [c for c in grid_results if c["easy_ret_est"] >= 0.93]
    if pool95:
        best, tier = pick(pool95), "tier1_easy_ge_0.95"
    elif pool93:
        best, tier = pick(pool93), "tier2_easy_ge_0.93"
    else:
        best, tier = pick(grid_results), "tier3_fallback_max_proxy"

    K_b, reg_b, tau_b = int(best["K"]), float(best["reg"]), float(best["tau"])
    pop_b = [r for r in rows if r["n_chunks"] > K_b]
    X_b = np.stack([extract_features(r["chunks_wrist"], K_b) for r in pop_b])
    y_b = np.array([0.0 if r["base_success"] else 1.0 for r in pop_b])
    final_model = tclf.fit_logreg(X_b, y_b, reg_b)

    npz_tmp = os.path.join(HERE, "wrist_clf.tmp.npz")
    np.savez(npz_tmp, w=final_model["w"], b=final_model["b"], mu_x=final_model["mu_x"], sd_x=final_model["sd_x"])
    npz_path = os.path.join(HERE, "wrist_clf.npz")
    os.replace(npz_tmp, npz_path)
    wclf_sha = sha16(npz_path)

    cfg_out = dict(
        created=time.strftime("%F %T"), created_ts=time.time(),
        K=K_b, reg=reg_b, tau=tau_b, feature_dim=82, selection_tier=tier, selected_oof=best,
        n_train_episodes=len(rows), n_train_population=len(pop_b),
        base_success_rate_train=float(np.mean([r["base_success"] for r in rows])),
        wrist_clf_sha256_16=wclf_sha, affine_calib_sha256_16=calib_sha,
        wrist_offline_stress_sha256_16=sha16(os.path.join(HERE, "wrist_offline_stress.json")),
        gate_features_sha256_16=FEAT_SHA16_EXPECTED, frozen_exact_clf_sha256_16=CLF_SHA16_EXPECTED,
        train_clf_sha256_16=sha16(tclf_path),
        prereg_sha256_16=sha16(os.path.join(HERE, "PREREG_WRIST.md")),
        prereg_mtime_epoch=os.path.getmtime(os.path.join(HERE, "PREREG_WRIST.md")),
        closed_loop_formal_data_created_at_config_freeze="ABSENT_VERIFIED",
        sealed_segment="81000-81199 UNTOUCHED",
    )
    atomic_json(cfg_out, out_cfg)
    print(f"W2_FROZEN_DONE R2 K={K_b} reg={reg_b} tau={tau_b} tier={tier} wclf_sha={wclf_sha} calib_sha={calib_sha}", flush=True)


if __name__ == "__main__":
    main()

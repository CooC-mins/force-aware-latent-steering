#!/usr/bin/env python3
"""CBF(ffp) vs Baseline vs GateSearch 三系统同进程对照评测（+10mm，新扩展段 761600–761849）。

纪律：
- 正式运行必须外部设置 CUBLAS_WORKSPACE_CONFIG=:4096:8 且未改动 PREREG（mtime 与启动时一致）；
- 三个系统在每个 ep_seed 上于同一进程内按固定顺序 System-Baseline -> System-GS -> System-CBF 串行执行；
- 权重路径直接读自 12-02 冻结 manifest.json 并逐个核对 sha256，杜绝串目录；
- 力指标全部由 corrected EnvForceExtractor（bulk contact.frame）现场采集；
- 硬拒绝 dev 79500–79599 与 sealed 81000–81199；smoke 仅用训练段 760900–760902 写独立 smoke 文件。
"""
import os
import sys
import time
import math
import json
import hashlib
import argparse
import warnings

warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)

from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from utils import load_base_policy
from stable_baselines3.dsrl.dsrl import DSRL
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance, StuckDetector
import importlib.util

from cbf_compare_core import (K, ACT, DT, MAX_CHUNKS, OFFSET_DX, SEED0, N_EPISODES, BLOCK_NAME,
                              POLICY_SEEDS, SALT, W_SALT, ARMS, assert_legal_seed, expected_ps,
                              CLF_SHA16_EXPECTED, FEAT_SHA16_EXPECTED)

NUT_ADR = 9
GS_DIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
MANIFEST_1202 = "/data/coding/dsrl/formal_reeval_96w_2026-12-02/manifest.json"
PREREG_PATH = os.path.join(HERE, "PREREG_CBF_COMPARE.md")


def sha256_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_16(p):
    return sha256_full(p)[:16]


def load_py_func(name, path, func_name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return getattr(m, func_name)


def run_episode(env, sim, rob, fx, base_policy, model, clf, predict_proba, extract_features,
                ep_seed, ps, offset_dx, use_gate, K_gate, tau_gate, force_flag=None):
    """统一回合循环：use_gate=False 时为纯策略 baseline 滚动（baseline 与 CBF 系统仅模型权重不同）。"""
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += offset_dx
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]
    flt = NormalAdmittance(f_th=15.0)
    flt.reset()
    det = StuckDetector()

    w_gen = torch.Generator(device="cpu").manual_seed(EpisodeRNGSync.derive_seed(ps, ep_seed, W_SALT))
    succeeded = False
    first_succ_chunk = None
    oe_fti, oe_ms_peak, oe_ms_postK_peak = 0.0, 0.0, 0.0
    mode = "pre"
    flagged = False
    p_fail = None
    feat_chunks = []
    w_norms = []
    n_w_inject = 0
    chunks_log = []
    z_preK_raw = []

    for ci in range(MAX_CHUNKS):
        use_search = use_gate and (mode == "search")
        if use_search:
            w = torch.randn(28, generator=w_gen, dtype=torch.float32)
            w_norms.append(float(w.norm()))
            w_in = w.reshape(1, ACT, 7).to("cuda")
            obs_b = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :],
                                    dtype=torch.float32, device="cuda")
            a_chunk = np.asarray(base_policy(obs_b, w_in, return_numpy=True)[0])
            n_w_inject += 1
        else:
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a

        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        f_sum, f_max = 0.0, 0.0
        for si in range(ACT):
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            a_use = flt.apply(a_raw, fx.read())[0] if use_search else a_raw
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            f_sum += oe_step
            f_max = max(f_max, oe_step)
            oe_fti += oe_step * DT
            oe_ms = float(fr_post["oe_ms"])
            oe_ms_peak = max(oe_ms_peak, oe_ms)
            if ci >= K_gate:
                oe_ms_postK_peak = max(oe_ms_postK_peak, oe_ms)
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci

        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        f_mean = f_sum / ACT
        disp_mm = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        if ci < K_gate:
            z_preK_raw.append(float(p_end[2]))
            feat_chunks.append(dict(obs23=np.asarray(obs, dtype=np.float64).tolist(),
                                    eef_z=float(p_end[2]), f_mean=float(f_mean), f_max=float(f_max),
                                    disp_mm=disp_mm))
        det.update(ci, p_end, f_mean, succeeded=succeeded)
        chunks_log.append([ci, round(float(p_end[2]), 6), round(disp_mm, 4), round(f_mean, 4), bool(succeeded)])

        if ci == K_gate - 1 and not succeeded and mode == "pre":
            if use_gate:
                if force_flag is None:
                    vec = extract_features(feat_chunks, K_gate)
                    p_fail = float(predict_proba(clf, vec[None, :])[0])
                    flagged = bool(p_fail >= tau_gate)
                else:
                    flagged = bool(force_flag)
                    p_fail = 1.0 if flagged else 0.0
            mode = "search" if flagged else "baseline"
            if flagged:
                flt.reset()

        if succeeded:
            break

    return dict(outcome="success" if succeeded else "fail", success=bool(succeeded),
                first_succ_chunk=first_succ_chunk, n_chunks=len(chunks_log),
                flagged=bool(flagged), p_fail=p_fail, gate_mode=mode,
                oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                oe_ms_postK_peak=round(oe_ms_postK_peak, 4),
                w_norm_mean=round(float(np.mean(w_norms)), 4) if w_norms else None,
                n_w_inject=n_w_inject, z_preK_raw=z_preK_raw, chunks=chunks_log)


def make_row(env, sim, rob, fx, base_policy, models_base, models_cbf, clf, predict_proba, extract_features,
             block, ep_seed, ps, K_gate, tau_gate, script_sha, force_flag=None):
    t0 = time.time()
    b = run_episode(env, sim, rob, fx, base_policy, models_base[ps], clf, predict_proba, extract_features,
                    ep_seed, ps, OFFSET_DX, False, K_gate, tau_gate)
    g = run_episode(env, sim, rob, fx, base_policy, models_base[ps], clf, predict_proba, extract_features,
                    ep_seed, ps, OFFSET_DX, True, K_gate, tau_gate, force_flag=force_flag)
    c = run_episode(env, sim, rob, fx, base_policy, models_cbf[ps], clf, predict_proba, extract_features,
                    ep_seed, ps, OFFSET_DX, False, K_gate, tau_gate)
    preK_common = min(len(b["z_preK_raw"]), len(g["z_preK_raw"]))
    preK_max_z_diff = max([abs(b["z_preK_raw"][i] - g["z_preK_raw"][i]) for i in range(preK_common)] + [0.0])
    unflag_eq = (bool(g["chunks"] == b["chunks"] and abs(g["oe_fti"] - b["oe_fti"]) < 1e-9
                      and g["n_chunks"] == b["n_chunks"]) if not g["flagged"] else None)
    return dict(
        ep_seed=int(ep_seed), policy_seed=int(ps), block=block, offset_dx=OFFSET_DX,
        K=K_gate, tau=tau_gate, script_sha256_16=script_sha, clf_sha256_16=CLF_SHA16_EXPECTED,
        base_success=b["success"], gs_success=g["success"], cbf_success=c["success"],
        gs_flagged=g["flagged"], gs_p_fail=g["p_fail"], unflagged_bitwise_equal=unflag_eq,
        preK_max_z_diff=preK_max_z_diff, elapsed_s=round(time.time() - t0, 2),
        **{"System-Baseline": b, "System-GS": g, "System-CBF": c},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha256_16(os.path.abspath(__file__))
    core_sha = sha256_16(os.path.join(HERE, "cbf_compare_core.py"))
    analyze_sha = sha256_16(os.path.join(HERE, "analyze_cbf_compare.py"))
    feat_path = os.path.join(GS_DIR, "gate_features.py")
    train_clf_path = os.path.join(GS_DIR, "train_gate_clf.py")
    sys.path.insert(0, GS_DIR)
    assert sha256_16(feat_path) == FEAT_SHA16_EXPECTED
    assert sha256_16(os.path.join(GS_DIR, "gate_clf.npz")) == CLF_SHA16_EXPECTED
    clf_cfg = json.load(open(os.path.join(GS_DIR, "clf_config.json")))
    assert sha256_16(train_clf_path) == clf_cfg["train_clf_sha256_16"]
    K_gate, tau_gate = int(clf_cfg["K"]), float(clf_cfg["tau"])
    extract_features = load_py_func("gs_feat_cbf", feat_path, "extract_features")
    predict_proba = load_py_func("gs_tclf_cbf", train_clf_path, "predict_proba")

    if not args.smoke:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
        assert os.path.exists(PREREG_PATH), "PREREG must exist before formal run"
    torch.use_deterministic_algorithms(True)

    # 读取 12-02 冻结 manifest 中 10 个权重路径并核验完整 sha256
    man = json.load(open(MANIFEST_1202))
    ckpt_paths, ckpt_sha_full = {}, {}
    for ps in POLICY_SEEDS:
        for kind, prefix in [("base", "baseline_seed"), ("cbf", "fixed_force_penalty_seed")]:
            info = man["checkpoints"][f"{prefix}{ps}"]
            rel = info["path"]
            abs_p = os.path.join("/data/coding/dsrl", rel) if not rel.startswith("/") else rel
            assert os.path.exists(abs_p), f"missing ckpt {abs_p}"
            h = sha256_full(abs_p)
            assert h == info["sha256"], f"ckpt sha mismatch {abs_p}: {h} != {info['sha256']}"
            ckpt_paths[(kind, ps)] = abs_p
            ckpt_sha_full[f"{kind}_seed{ps}"] = h

    out_path = os.path.join(HERE, "smoke_records.jsonl") if args.smoke else os.path.join(HERE, "cbf_compare_episodes.jsonl")
    meta_path = os.path.join(HERE, "smoke_meta.json") if args.smoke else os.path.join(HERE, "cbf_compare_meta.json")
    done = set()
    if not args.smoke:
        prereg_mtime_epoch = os.path.getmtime(PREREG_PATH)
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            if prev["script_sha256_16"] != script_sha or prev["core_sha256_16"] != core_sha:
                raise SystemExit("Refuse append: code hash changed")
            if abs(prev["prereg_mtime_epoch"] - prereg_mtime_epoch) > 1e-3:
                raise SystemExit("Refuse append: PREREG file modified after formal start")
        else:
            assert not os.path.exists(out_path)
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), created_ts=time.time(),
                               prereg_mtime_epoch=prereg_mtime_epoch,
                               cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                               script_sha256_16=script_sha, core_sha256_16=core_sha, analyze_sha256_16=analyze_sha,
                               gate_clf_sha256_16=CLF_SHA16_EXPECTED, K=K_gate, tau=tau_gate,
                               offset_dx=OFFSET_DX, seed0=SEED0, n=N_EPISODES, block=BLOCK_NAME,
                               ckpt_sha256_full=ckpt_sha_full, cbf_training_penalty="cfrc_ext on 3 gripper bodies >400N -> -0.001*(F-400)^2 reward penalty (fixed_force_penalty)",
                               sealed_segment="81000-81199 UNTOUCHED"), f, indent=2)
        if os.path.exists(out_path):
            for l in open(out_path):
                try:
                    d = json.loads(l)
                    done.add(d["ep_seed"])
                except Exception:
                    pass

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)
    base_policy = load_base_policy(cfg)
    models_base = {ps: DSRL.load(ckpt_paths[("base", ps)], env=None, device="cuda",
                                 custom_objects={"diffusion_policy": base_policy}) for ps in POLICY_SEEDS}
    models_cbf = {ps: DSRL.load(ckpt_paths[("cbf", ps)], env=None, device="cuda",
                                custom_objects={"diffusion_policy": base_policy}) for ps in POLICY_SEEDS}
    npz = np.load(os.path.join(GS_DIR, "gate_clf.npz"))
    clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}

    fout = open(out_path, "a")
    t_start = time.time()
    if args.smoke:
        for bname, seed, ps, ff in [("SMOKE_real_1", 760900, 1, None), ("SMOKE_real_2", 760901, 2, None), ("SMOKE_forced", 760902, 1, True)]:
            row = make_row(env, sim, rob, fx, base_policy, models_base, models_cbf, clf, predict_proba, extract_features,
                           bname, seed, ps, K_gate, tau_gate, script_sha, force_flag=ff)
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            print(f"[CBF SMOKE {bname} seed={seed}] base={row['base_success']} gs_flag={row['gs_flagged']} "
                  f"gs={row['gs_success']} cbf={row['cbf_success']} unflag_eq={row['unflagged_bitwise_equal']} "
                  f"preK_diff={row['preK_max_z_diff']:.2e}", flush=True)
        fout.close()
        last3 = [json.loads(l) for l in open(out_path)][-3:]
        for r in last3:
            assert r["preK_max_z_diff"] == 0.0
            if r["unflagged_bitwise_equal"] is not None:
                assert r["unflagged_bitwise_equal"] is True
        print("CBF_SMOKE_PASS", flush=True)
        return

    n_done_this = 0
    for i in range(N_EPISODES):
        ep_seed = SEED0 + i
        assert_legal_seed(ep_seed)
        if ep_seed in done:
            continue
        ps = expected_ps(ep_seed)
        row = make_row(env, sim, rob, fx, base_policy, models_base, models_cbf, clf, predict_proba, extract_features,
                       BLOCK_NAME, ep_seed, ps, K_gate, tau_gate, script_sha, force_flag=None)
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        n_done_this += 1
        if n_done_this % 10 == 0 or i == 0:
            print(f"[CBF_CMP {i+1}/{N_EPISODES}] seed={ep_seed} ps={ps} base={int(row['base_success'])} "
                  f"gs={int(row['gs_success'])}(flag={int(row['gs_flagged'])}) cbf={int(row['cbf_success'])} "
                  f"unflag_mis={int(row['unflagged_bitwise_equal'] is False)} elapsed={time.time()-t_start:.0f}s", flush=True)
    fout.close()
    print("CBF_CMP_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()

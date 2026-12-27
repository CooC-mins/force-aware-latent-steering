#!/usr/bin/env python3
"""Gated Latent Handoff 可行性快照分支仿真（纯训练段 fresh seeds 760500–760619，零 dev/sealed）。

方法：跑 baseline 全程（0..99）记录 baseline 结局与 pre-K20 特征及 FTI/峰值；若未在 K=20 前成功，在 ci==19 末
用冻结分类器判 p_fail/flagged 并用 capture_stuck_snapshot 捕获物理快照。随后从同一快照分叉跑两个 CBF actor
交接变体（H_CBF 与 H_CBF_ADM，两者共享同一 branch_seed 扩散随机序列）。利用 assemble_counterfactual 精确组装
“未标记恒走 baseline、标记交接”的闭环门控策略反事实结果（未标记 I=0 恒等由协议构造严格成立）。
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
from src.steer_comply import (EpisodeRNGSync, EnvForceExtractor, NormalAdmittance,
                              capture_stuck_snapshot, restore_stuck_snapshot)
import importlib.util

from handoff_core import (K, ACT, DT, MAX_CHUNKS, OFFSET_DX, SALT, HANDOFF_SALT, POLICY_SEEDS, FEAS_SEED0, FEAS_N,
                          FEAS_BLOCK, VARIANTS, assert_feas_seed, expected_ps,
                          assemble_counterfactual, CLF_SHA16_EXPECTED, FEAT_SHA16_EXPECTED)

NUT_ADR = 9
GS_DIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
MANIFEST_1202 = "/data/coding/dsrl/formal_reeval_96w_2026-12-02/manifest.json"
PREREG_PATH = os.path.join(HERE, "PREREG_HANDOFF_FEAS.md")

R = "logs/robomimic-dsrl"
CKPTS_BASE = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}


def sha256_full(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sha16(p):
    return sha256_full(p)[:16]


def load_py_func(name, path, func_name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return getattr(m, func_name)


def run_baseline_capture(env, e, sim, rob, fx, model, K_gate, tau_gate, extract_features, predict_proba,
                         clf, ep_seed, ps, force_flag=None):
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]

    oe_fti, oe_ms_peak = 0.0, 0.0
    succeeded = False
    first_succ_chunk = None
    feat_chunks = []
    snap = None
    p_fail, flagged = None, False

    for ci in range(MAX_CHUNKS):
        obs_b = obs[None, :] if np.ndim(obs) == 1 else obs
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        f_sum, f_max = 0.0, 0.0
        for si in range(ACT):
            obs, _r, _d, info_i = env.step(np.asarray(a_chunk[si], dtype=np.float64))
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            f_sum += oe_step
            f_max = max(f_max, oe_step)
            oe_fti += oe_step * DT
            oe_ms_peak = max(oe_ms_peak, float(fr_post["oe_ms"]))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci

        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        f_mean = f_sum / ACT
        disp_mm = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        if ci < K_gate:
            feat_chunks.append(dict(obs23=np.asarray(obs, dtype=np.float64).tolist(),
                                    eef_z=float(p_end[2]), f_mean=float(f_mean), f_max=float(f_max),
                                    disp_mm=disp_mm))
        if ci == K_gate - 1 and not succeeded:
            pre_fti, pre_ms = round(oe_fti, 4), round(oe_ms_peak, 4)
            if force_flag is not None:
                flagged, p_fail = bool(force_flag), (1.0 if force_flag else 0.0)
            else:
                vec = extract_features(feat_chunks, K_gate)
                p_fail = float(predict_proba(clf, vec[None, :])[0])
                flagged = bool(p_fail >= tau_gate)
            snap = capture_stuck_snapshot(e, sim, rob, None, dict(ep_seed=int(ep_seed), K=K_gate),
                                          obs_fn=lambda: np.array(obs, dtype=np.float64, copy=True))

        if succeeded:
            break

    return dict(base=dict(success=bool(succeeded), oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                          n_chunks=ci + 1, first_succ_chunk=first_succ_chunk),
                p_fail=p_fail, flagged=bool(flagged), snap=snap,
                pre_fti=(pre_fti if snap is not None else round(oe_fti, 4)),
                pre_ms=(pre_ms if snap is not None else round(oe_ms_peak, 4)))


def run_branch_from_snap(env, e, sim, rob, fx, cbf_model, snap, variant, branch_seed, pre_fti, pre_ms):
    # 与 run_fdm_study 完全相同的恢复签名（e 为解包底层 robosuite env，rob 为 e.robots[0]）
    obs = restore_stuck_snapshot(e, sim, rob, None, snap)
    obs = np.asarray(obs, dtype=np.float32)
    torch.manual_seed(int(branch_seed))
    flt = NormalAdmittance(f_th=15.0)
    flt.reset()
    use_flt = (variant == "H_CBF_ADM")

    b_fti, b_ms = 0.0, 0.0
    succeeded = False
    first_ci = None
    n_b = 0
    for ci in range(K, MAX_CHUNKS):
        obs_b = obs[None, :] if obs.ndim == 1 else obs
        with torch.no_grad():
            act, _ = cbf_model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
        for sj in range(ACT):
            a_raw = np.asarray(a_chunk[sj], dtype=np.float64)
            a_use = flt.apply(a_raw, fx.read())[0] if use_flt else a_raw
            obs, _r, _d, info_i = env.step(a_use)
            obs = np.asarray(obs, dtype=np.float32)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            b_fti += oe_step * DT
            b_ms = max(b_ms, float(fr_post["oe_ms"]))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_ci is None:
                first_ci = ci
        n_b = ci - K + 1
        if succeeded:
            break
    return dict(success=bool(succeeded), pre_fti=pre_fti, pre_ms=pre_ms,
                branch_fti=round(b_fti, 4), branch_ms=round(b_ms, 4),
                first_succ_total_chunk=first_ci, n_branch_chunks=n_b)


def make_row(env, e, sim, rob, fx, base_policy, models_base, models_cbf, clf, predict_proba, extract_features,
             K_gate, tau_gate, script_sha, ep_seed, ps, block, force_flag=None):
    t0 = time.time()
    bc = run_baseline_capture(env, e, sim, rob, fx, models_base[ps], K_gate, tau_gate,
                              extract_features, predict_proba, clf, ep_seed, ps, force_flag=force_flag)
    base = bc["base"]
    branch_seed = EpisodeRNGSync.derive_seed(ps, ep_seed, HANDOFF_SALT)
    row = dict(ep_seed=int(ep_seed), policy_seed=int(ps), block=block, offset_dx=OFFSET_DX,
               K=K_gate, tau=tau_gate, script_sha256_16=script_sha, clf_sha256_16=CLF_SHA16_EXPECTED,
               base=base, p_fail=bc["p_fail"], flagged=bc["flagged"], branch_executed=bc["snap"] is not None,
               branch_seed=int(branch_seed), elapsed_s=0.0)
    if bc["snap"] is not None:
        for v in VARIANTS:
            br = run_branch_from_snap(env, e, sim, rob, fx, models_cbf[ps], bc["snap"], v,
                                      branch_seed, bc["pre_fti"], bc["pre_ms"])
            asm = assemble_counterfactual(base, bc["flagged"], br, K_gate)
            row[f"branch_{v}_raw"] = br
            row[f"handoff_{v}"] = asm
    else:
        # K 之前已成功结束：闭环门控永不触发，精确等于 baseline
        dummy = dict(success=False, pre_fti=bc["pre_fti"], pre_ms=bc["pre_ms"], branch_fti=0.0, branch_ms=0.0)
        for v in VARIANTS:
            row[f"branch_{v}_raw"] = None
            row[f"handoff_{v}"] = assemble_counterfactual(base, False, dummy, K_gate)
    row["elapsed_s"] = round(time.time() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha16(os.path.abspath(__file__))
    core_sha = sha16(os.path.join(HERE, "handoff_core.py"))
    analyze_sha = sha16(os.path.join(HERE, "analyze_handoff_feas.py"))
    feat_path = os.path.join(GS_DIR, "gate_features.py")
    train_clf_path = os.path.join(GS_DIR, "train_gate_clf.py")
    sys.path.insert(0, GS_DIR)
    assert sha16(feat_path) == FEAT_SHA16_EXPECTED
    assert sha16(os.path.join(GS_DIR, "gate_clf.npz")) == CLF_SHA16_EXPECTED
    clf_cfg = json.load(open(os.path.join(GS_DIR, "clf_config.json")))
    assert sha16(train_clf_path) == clf_cfg["train_clf_sha256_16"]
    K_gate, tau_gate = int(clf_cfg["K"]), float(clf_cfg["tau"])
    extract_features = load_py_func("hf_feat", feat_path, "extract_features")
    predict_proba = load_py_func("hf_tclf", train_clf_path, "predict_proba")

    if not args.smoke:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
        assert os.path.exists(PREREG_PATH)
    torch.use_deterministic_algorithms(True)

    # CBF 权重路径与完整 sha256 从 12-02 manifest 核验读取
    man = json.load(open(MANIFEST_1202))
    cbf_paths = {}
    cbf_sha_full = {}
    for ps in POLICY_SEEDS:
        info = man["checkpoints"][f"fixed_force_penalty_seed{ps}"]
        p = info["path"] if os.path.isabs(info["path"]) else os.path.join("/data/coding/dsrl", info["path"])
        h = sha256_full(p)
        assert h == info["sha256"]
        cbf_paths[ps] = p
        cbf_sha_full[f"fixed_force_penalty_seed{ps}"] = h

    out_path = os.path.join(HERE, "smoke_records.jsonl") if args.smoke else os.path.join(HERE, "feas_branches.jsonl")
    meta_path = os.path.join(HERE, "smoke_meta.json") if args.smoke else os.path.join(HERE, "feas_meta.json")
    done = set()
    if not args.smoke:
        prereg_mtime_epoch = os.path.getmtime(PREREG_PATH)
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            assert prev["script_sha256_16"] == script_sha and prev["core_sha256_16"] == core_sha
            assert abs(prev["prereg_mtime_epoch"] - prereg_mtime_epoch) < 1e-3, "PREREG modified"
        else:
            assert not os.path.exists(out_path)
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), created_ts=time.time(),
                               prereg_mtime_epoch=prereg_mtime_epoch, script_sha256_16=script_sha,
                               core_sha256_16=core_sha, analyze_sha256_16=analyze_sha,
                               gate_clf_sha256_16=CLF_SHA16_EXPECTED, K=K_gate, tau=tau_gate,
                               offset_dx=OFFSET_DX, seed0=FEAS_SEED0, n=FEAS_N, block=FEAS_BLOCK,
                               cbf_ckpt_sha256_full=cbf_sha_full,
                               base_dp_ckpt_sha256=sha256_full(cfg.base_policy_path),
                               cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG")), f, indent=2)
        if os.path.exists(out_path):
            for l in open(out_path):
                try:
                    done.add(json.loads(l)["ep_seed"])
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
    models_base = {ps: DSRL.load(CKPTS_BASE[ps], env=None, device="cuda", custom_objects={"diffusion_policy": base_policy})
                   for ps in POLICY_SEEDS}
    models_cbf = {ps: DSRL.load(cbf_paths[ps], env=None, device="cuda", custom_objects={"diffusion_policy": base_policy})
                  for ps in POLICY_SEEDS}
    shared_base_ok = all(models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy for ps in POLICY_SEEDS)
    assert shared_base_ok, "base diffusion object not shared"
    npz = np.load(os.path.join(GS_DIR, "gate_clf.npz"))
    clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}

    if args.smoke:
        rows = []
        # 760001 为已知 baseline 失败训练种子（必到 K=20 并产快照），760900 强制标记测试门控组装
        specs = [("smoke_real", 760001, 2, None), ("smoke_forced_flag", 760900, 1, True)]
        with open(out_path, "w") as fout:
            for bname, seed, ps, ff in specs:
                r = make_row(env, e, sim, rob, fx, base_policy, models_base, models_cbf, clf, predict_proba,
                             extract_features, K_gate, tau_gate, script_sha, seed, ps, bname, force_flag=ff)
                assert r["branch_executed"], f"smoke expected snapshot branch at seed {seed}"
                rows.append(r)
                fout.write(json.dumps(r) + "\n")
                fout.flush()
                print(f"[HF SMOKE {bname} seed={seed}] base_succ={r['base']['success']} flag={r['flagged']} "
                      f"H_CBF_succ={r['handoff_H_CBF']['success']} H_CBF_ADM_succ={r['handoff_H_CBF_ADM']['success']}", flush=True)
        # 端到端复现性核验：重新整跑第一行 make_row（除 elapsed_s 外所有字段必须完全一致）
        r_repeat = make_row(env, e, sim, rob, fx, base_policy, models_base, models_cbf, clf, predict_proba,
                            extract_features, K_gate, tau_gate, script_sha, 760001, 2, "smoke_real", force_flag=None)
        a0 = dict(rows[0]); a1 = dict(r_repeat)
        a0.pop("elapsed_s"); a1.pop("elapsed_s")
        assert a0 == a1, "make_row is NOT bitwise repeatable across two runs!"
        print("HANDOFF_SMOKE_PASS (repeatable=True, shared_base_diffusion=True)", flush=True)
        return

    fout = open(out_path, "a")
    t0 = time.time()
    n_new = 0
    for i in range(FEAS_N):
        ep_seed = FEAS_SEED0 + i
        assert_feas_seed(ep_seed)
        if ep_seed in done:
            continue
        ps = expected_ps(ep_seed)
        row = make_row(env, e, sim, rob, fx, base_policy, models_base, models_cbf, clf, predict_proba,
                       extract_features, K_gate, tau_gate, script_sha, ep_seed, ps, FEAS_BLOCK, force_flag=None)
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        n_new += 1
        if n_new % 10 == 0 or i == 0:
            print(f"[HF feas {i+1}/{FEAS_N}] seed={ep_seed} base={int(row['base']['success'])} flag={int(row['flagged'])} "
                  f"HC={int(row['handoff_H_CBF']['success'])} HCA={int(row['handoff_H_CBF_ADM']['success'])} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print("HANDOFF_FEAS_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()

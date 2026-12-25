#!/usr/bin/env python3
"""W3：腕力传感器非理想下 GateSearch 门控鲁棒性闭环评测（新扩展段 761200–761399，+10mm）。

4 臂同进程固定顺序：Baseline -> Exact-GS -> R1c -> R2。
所有臂的搜索后段（一旦被标记）均使用相同的独立 w 随机流与 exact-force NormalAdmittance(f_th=15)，
因此门控臂之间的差异仅来自门控看到的特征与门控阈值（隔离“门控传感输入”单变量）。
所有真实物理力真值指标 oe_fti / oe_ms_* 一律由 corrected EnvForceExtractor 采集。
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
GS_DIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
sys.path.insert(0, GS_DIR)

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

from wrist_sensor_model import WristSensorModel6D
from wrist_exp_core import (ACT, DT, MAX_CHUNKS, POSTK_METRIC_START, OFFSET_DX, SALT, W_SALT, SENSOR_SALT,
                            SENSOR_PARAMS, POLICY_SEEDS, EVAL_SEED0, EVAL_N, ALL_ARMS, GATE_ARMS,
                            assert_eval_seed, expected_ps_eval, arm_wrist_features,
                            CLF_SHA16_EXPECTED, FEAT_SHA16_EXPECTED)

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
NUT_ADR = 9
PREREG_PATH = os.path.join(HERE, "PREREG_WRIST.md")


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def load_py_func(name, path, func_name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return getattr(m, func_name)


def run_one(env, sim, rob, fx, base_policy, model, feat_mode, clf, K_arm, tau_arm, calib,
            extract_features, predict_proba, ep_seed, ps, force_flag=None):
    assert feat_mode in ("exact", "wrist_r1c", "wrist_raw")
    use_gate = (clf is not None)
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]

    s_seed = EpisodeRNGSync.derive_seed(ps, ep_seed, SENSOR_SALT)
    sens = WristSensorModel6D(sim, ref_site_id=rob.eef_site_id, rng=np.random.default_rng(s_seed), **SENSOR_PARAMS)
    sens.reset_for_episode(rob, tare_now=True)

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
    feat_ex, feat_wr = [], []
    z_first20 = []
    traj = []

    K_feat_max = max(30, K_arm)
    for ci in range(MAX_CHUNKS):
        use_search = use_gate and (mode == "search")
        if use_search:
            w = torch.randn(28, generator=w_gen, dtype=torch.float32)
            w_in = w.reshape(1, ACT, 7).to("cuda")
            obs_b = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :],
                                    dtype=torch.float32, device="cuda")
            a_chunk = np.asarray(base_policy(obs_b, w_in, return_numpy=True)[0])
        else:
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a

        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        f_sum, f_max = 0.0, 0.0
        wf_list = []
        for si in range(ACT):
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            # 所有门控臂的导纳输入统一用 exact fx.read()（隔离门控特征单变量，PREREG 明确披露）
            a_use = flt.apply(a_raw, fx.read())[0] if use_search else a_raw
            obs, _r, _d, info_i = env.step(a_use)
            w6 = sens.advance_step(rob)
            wf_list.append(sens.scalar_force_mag(w6))
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            f_sum += oe_step
            f_max = max(f_max, oe_step)
            oe_fti += oe_step * DT
            oe_ms = float(fr_post["oe_ms"])
            oe_ms_peak = max(oe_ms_peak, oe_ms)
            if ci >= POSTK_METRIC_START:
                oe_ms_postK_peak = max(oe_ms_postK_peak, oe_ms)
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci

        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        f_mean = f_sum / ACT
        wf_mean = float(np.mean(wf_list))
        disp_mm = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        if ci < 20:
            z_first20.append(float(p_end[2]))
        if ci < K_feat_max:
            obs_l = np.asarray(obs, dtype=np.float64).tolist()
            feat_ex.append(dict(obs23=obs_l, eef_z=float(p_end[2]), f_mean=float(f_mean), f_max=float(f_max), disp_mm=disp_mm))
            feat_wr.append(dict(obs23=obs_l, eef_z=float(p_end[2]), f_mean=wf_mean, f_max=float(max(wf_list)), disp_mm=disp_mm))
        det.update(ci, p_end, f_mean, succeeded=succeeded)
        traj.append([ci, round(float(p_end[2]), 6), round(disp_mm, 4), round(f_mean, 4), round(wf_mean, 4), bool(succeeded)])

        if ci == K_arm - 1 and not succeeded and mode == "pre":
            if use_gate:
                if force_flag is not None:
                    flagged = bool(force_flag)
                    p_fail = 1.0 if flagged else 0.0
                else:
                    if feat_mode == "exact":
                        vec = extract_features(feat_ex[:K_arm], K_arm)
                    elif feat_mode == "wrist_r1c":
                        vec = extract_features(arm_wrist_features(feat_wr[:K_arm], "R1c", K_arm, calib), K_arm)
                    else:
                        vec = extract_features(feat_wr[:K_arm], K_arm)
                    p_fail = float(predict_proba(clf, vec[None, :])[0])
                    flagged = bool(p_fail >= tau_arm)
            mode = "search" if flagged else "baseline"
            if flagged:
                flt.reset()

        if succeeded:
            break

    return dict(outcome="success" if succeeded else "fail", success=bool(succeeded),
                first_succ_chunk=first_succ_chunk, n_chunks=len(traj),
                flagged=bool(flagged), p_fail=p_fail, gate_K=int(K_arm), gate_tau=float(tau_arm),
                oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                oe_ms_postK_peak=round(oe_ms_postK_peak, 4), z_first20=z_first20, chunks=traj)


def make_row(env, sim, rob, fx, base_policy, models, gates_cfg, predict_proba, extract_features, script_sha,
             ep_seed, ps, block, force_flag=None):
    t0 = time.time()
    b = run_one(env, sim, rob, fx, base_policy, models[ps], "exact", None, 20, 0.0, None,
                extract_features, predict_proba, ep_seed, ps, force_flag=None)
    row = dict(ep_seed=int(ep_seed), policy_seed=int(ps), block=block, offset_dx=OFFSET_DX,
               script_sha256_16=script_sha, Baseline=b)
    for arm in GATE_ARMS:
        cfg_a = gates_cfg[arm]
        ep = run_one(env, sim, rob, fx, base_policy, models[ps], cfg_a["feat_mode"], cfg_a["clf"],
                     cfg_a["K"], cfg_a["tau"], cfg_a.get("calib"), extract_features, predict_proba,
                     ep_seed, ps, force_flag=force_flag)
        common_n = min(len(b["z_first20"]), len(ep["z_first20"]))
        preK_d = max([abs(b["z_first20"][i] - ep["z_first20"][i]) for i in range(common_n)] + [0.0])
        unflag_eq = (bool(ep["chunks"] == b["chunks"] and abs(ep["oe_fti"] - b["oe_fti"]) < 1e-9
                          and ep["n_chunks"] == b["n_chunks"]) if not ep["flagged"] else None)
        row[arm] = ep
        row[f"{arm}_preK_max_z_diff"] = preK_d
        row[f"{arm}_unflagged_bitwise_equal"] = unflag_eq
    row["elapsed_s"] = round(time.time() - t0, 2)
    return row


def load_frozen_gates():
    feat_path = os.path.join(GS_DIR, "gate_features.py")
    tclf_path = os.path.join(GS_DIR, "train_gate_clf.py")
    extract_features = load_py_func("wf_feat_mod", feat_path, "extract_features")
    predict_proba = load_py_func("wf_tclf_mod", tclf_path, "predict_proba")

    exact_clf_path = os.path.join(GS_DIR, "gate_clf.npz")
    assert sha16(exact_clf_path) == CLF_SHA16_EXPECTED
    assert sha16(feat_path) == FEAT_SHA16_EXPECTED
    e_cfg = json.load(open(os.path.join(GS_DIR, "clf_config.json")))
    npz = np.load(exact_clf_path)
    e_clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}

    r2_cfg_path = os.path.join(HERE, "wrist_r2_config.json")
    calib_path = os.path.join(HERE, "affine_calib.json")
    wclf_path = os.path.join(HERE, "wrist_clf.npz")
    r2_cfg = json.load(open(r2_cfg_path))
    assert sha16(wclf_path) == r2_cfg["wrist_clf_sha256_16"]
    assert sha16(calib_path) == r2_cfg["affine_calib_sha256_16"]
    assert sha16(feat_path) == r2_cfg["gate_features_sha256_16"]
    wnpz = np.load(wclf_path)
    w_clf = {k: wnpz[k] for k in ("w", "b", "mu_x", "sd_x")}
    calib = json.load(open(calib_path))

    gates = {
        "Exact-GS": dict(feat_mode="exact", clf=e_clf, K=int(e_cfg["K"]), tau=float(e_cfg["tau"])),
        "R1c": dict(feat_mode="wrist_r1c", clf=e_clf, K=int(e_cfg["K"]), tau=float(e_cfg["tau"]), calib=calib),
        "R2": dict(feat_mode="wrist_raw", clf=w_clf, K=int(r2_cfg["K"]), tau=float(r2_cfg["tau"])),
    }
    return gates, predict_proba, extract_features, dict(
        exact_clf_sha=sha16(exact_clf_path), wrist_clf_sha=sha16(wclf_path),
        calib_sha=sha16(calib_path), r2_cfg_sha=sha16(r2_cfg_path), r2_K=int(r2_cfg["K"]), r2_tau=float(r2_cfg["tau"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha16(os.path.abspath(__file__))
    gates, predict_proba, extract_features, finfo = load_frozen_gates()

    if not args.smoke:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG required")
        assert os.path.exists(PREREG_PATH)
    torch.use_deterministic_algorithms(True)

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
    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda", custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}

    if args.smoke:
        out_path = os.path.join(HERE, "wrist_smoke_closedloop.jsonl")
        with open(out_path, "w") as fout:
            for bname, seed, ps, ff in [("SMOKE_P_a", 760900, 1, None), ("SMOKE_P_b", 760901, 2, None),
                                        ("SMOKE_P_c", 760901, 5, None), ("SMOKE_forced", 760902, 1, True)]:
                row = make_row(env, sim, rob, fx, base_policy, models, gates, predict_proba, extract_features,
                               script_sha, seed, ps, bname, force_flag=ff)
                fout.write(json.dumps(row) + "\n")
                fout.flush()
                print(f"[W3 SMOKE {bname} seed={seed} ps={ps}] base={int(row['Baseline']['success'])} "
                      + " ".join(f"{a}:(f={int(row[a]['flagged'])},s={int(row[a]['success'])})" for a in GATE_ARMS), flush=True)
        rows = [json.loads(l) for l in open(out_path)]
        for r in rows:
            for a in GATE_ARMS:
                assert r[f"{a}_preK_max_z_diff"] == 0.0, f"smoke preK diff nonzero {a}: {r[f'{a}_preK_max_z_diff']}"
                if r[f"{a}_unflagged_bitwise_equal"] is not None:
                    assert r[f"{a}_unflagged_bitwise_equal"] is True, f"smoke unflagged mismatch {a}"
        print("WRIST_SMOKE_PASS", flush=True)
        return

    out_path = os.path.join(HERE, "wrist_eval_episodes.jsonl")
    meta_path = os.path.join(HERE, "wrist_eval_meta.json")
    done = set()
    prereg_mtime_epoch = os.path.getmtime(PREREG_PATH)
    if os.path.exists(meta_path):
        prev = json.load(open(meta_path))
        assert prev["script_sha256_16"] == script_sha, "script hash changed"
        assert abs(prev["prereg_mtime_epoch"] - prereg_mtime_epoch) < 1e-3, "PREREG modified after start"
        assert prev["frozen_models"]["wrist_clf_sha"] == finfo["wrist_clf_sha"], "wrist clf changed mid-run"
    else:
        assert not os.path.exists(out_path)
        with open(meta_path, "w") as f:
            json.dump(dict(created=time.strftime("%F %T"), created_ts=time.time(),
                           prereg_mtime_epoch=prereg_mtime_epoch, script_sha256_16=script_sha,
                           sensor_params=SENSOR_PARAMS, offset_dx=OFFSET_DX, seed0=EVAL_SEED0, n=EVAL_N,
                           frozen_models=finfo, cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                           w2_config_mtime_epoch=os.path.getmtime(os.path.join(HERE, "wrist_r2_config.json"))), f, indent=2)
    if os.path.exists(out_path):
        for l in open(out_path):
            try:
                done.add(json.loads(l)["ep_seed"])
            except Exception:
                pass

    fout = open(out_path, "a")
    t0 = time.time()
    n_new = 0
    for i in range(EVAL_N):
        ep_seed = EVAL_SEED0 + i
        assert_eval_seed(ep_seed)
        if ep_seed in done:
            continue
        ps = expected_ps_eval(ep_seed)
        row = make_row(env, sim, rob, fx, base_policy, models, gates, predict_proba, extract_features,
                       script_sha, ep_seed, ps, "WRIST_EVAL_761200_761399", force_flag=None)
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        n_new += 1
        if n_new % 10 == 0 or i == 0:
            print(f"[W3 eval {i+1}/{EVAL_N}] seed={ep_seed} base={int(row['Baseline']['success'])} "
                  + " ".join(f"{a}:f={int(row[a]['flagged'])},s={int(row[a]['success'])}" for a in GATE_ARMS)
                  + f" elapsed={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print("W3_EVAL_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()

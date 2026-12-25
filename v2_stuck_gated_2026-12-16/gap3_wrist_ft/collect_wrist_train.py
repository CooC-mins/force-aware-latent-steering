#!/usr/bin/env python3
"""W1：训练段 baseline 腕力特征采集（760000–760499，共 500 局，+10mm，供 R1c 仿射校准与 R2 分类器训练）。

协议与 GateSearch v1 baseline 完全一致（predict_diffused deterministic=False，无滤波，成功即停），
每个物理控制步恰调用一次 WristSensorModel6D.advance_step（独立 np.random.Generator，不碰全局 torch/np RNG）。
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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor

from wrist_sensor_model import WristSensorModel6D
from wrist_exp_core import (ACT, DT, MAX_CHUNKS, OFFSET_DX, SALT, SENSOR_SALT, SENSOR_PARAMS, POLICY_SEEDS,
                            assert_train_seed, expected_ps_train)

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


def run_w1_episode(env, sim, rob, fx, model, ep_seed, ps):
    assert 760000 <= int(ep_seed) <= 760999
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]

    s_seed = EpisodeRNGSync.derive_seed(ps, ep_seed, SENSOR_SALT)
    sens = WristSensorModel6D(sim, ref_site_id=rob.eef_site_id, rng=np.random.default_rng(s_seed), **SENSOR_PARAMS)
    # 在标准初始零动作步后做单点无噪世界系基准去皮；不增加任何物理步，不改变 baseline 轨迹
    sens.reset_for_episode(rob, tare_now=True)

    succeeded = False
    first_succ_chunk = None
    oe_fti, oe_ms_peak = 0.0, 0.0
    chunks_exact, chunks_wrist = [], []

    for ci in range(MAX_CHUNKS):
        obs_b = obs[None, :] if obs.ndim == 1 else obs
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        f_sum, f_max = 0.0, 0.0
        wf_list = []
        for si in range(ACT):
            obs, _r, _d, info_i = env.step(np.asarray(a_chunk[si], dtype=np.float64))
            w6 = sens.advance_step(rob)
            wf_list.append(sens.scalar_force_mag(w6))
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
        obs_l = np.asarray(obs, dtype=np.float64).tolist()
        chunks_exact.append(dict(obs23=obs_l, eef_z=float(p_end[2]), f_mean=float(f_mean),
                                 f_max=float(f_max), disp_mm=disp_mm))
        chunks_wrist.append(dict(obs23=obs_l, eef_z=float(p_end[2]),
                                 f_mean=float(np.mean(wf_list)), f_max=float(max(wf_list)),
                                 disp_mm=disp_mm))
        if succeeded:
            break

    return dict(ep_seed=int(ep_seed), policy_seed=int(ps), base_success=bool(succeeded),
                outcome="success" if succeeded else "fail", n_chunks=len(chunks_exact),
                first_succ_chunk=first_succ_chunk, oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                sensor_bias_f_norm_N=round(sens.current_bias_force_norm, 4),
                chunks=chunks_exact, chunks_wrist=chunks_wrist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha16(os.path.abspath(__file__))
    if not args.smoke:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
        assert os.path.exists(PREREG_PATH)
    torch.use_deterministic_algorithms(True)

    out_path = os.path.join(HERE, "smoke_train_wrist.jsonl") if args.smoke else os.path.join(HERE, "wrist_train_episodes.jsonl")
    meta_path = os.path.join(HERE, "smoke_train_meta.json") if args.smoke else os.path.join(HERE, "wrist_train_meta.json")
    done = set()
    if not args.smoke:
        prereg_mtime_epoch = os.path.getmtime(PREREG_PATH)
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            assert prev["script_sha256_16"] == script_sha, "script hash changed"
            assert abs(prev["prereg_mtime_epoch"] - prereg_mtime_epoch) < 1e-3, "PREREG modified after W1 start"
        else:
            assert not os.path.exists(out_path)
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), created_ts=time.time(),
                               prereg_mtime_epoch=prereg_mtime_epoch, script_sha256_16=script_sha,
                               sensor_params=SENSOR_PARAMS, offset_dx=OFFSET_DX, seed0=760000, n=500,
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
    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda", custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}

    fout = open(out_path, "a")
    t0 = time.time()
    if args.smoke:
        for ep_seed, ps in [(760900, 1), (760901, 2)]:
            assert 760000 <= ep_seed <= 760999  # 冒烟用训练大段内正式 500 采集段外的惯例 seed
            rec = run_w1_episode(env, sim, rob, fx, models[ps], ep_seed, ps)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            print(f"[W1 SMOKE {ep_seed}] succ={rec['base_success']} n={rec['n_chunks']} "
                  f"bias_f={rec['sensor_bias_f_norm_N']} feat_len={len(rec['chunks_wrist'])}", flush=True)
        fout.close()
        assert os.path.getsize(out_path) > 0
        print("W1_SMOKE_PASS", flush=True)
        return

    n_new = 0
    for i in range(500):
        ep_seed = 760000 + i
        assert_train_seed(ep_seed)
        if ep_seed in done:
            continue
        ps = expected_ps_train(ep_seed)
        rec = run_w1_episode(env, sim, rob, fx, models[ps], ep_seed, ps)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        n_new += 1
        if n_new % 25 == 0 or i == 0:
            print(f"[W1 train {i+1}/500] succ={rec['base_success']} n={rec['n_chunks']} elapsed={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print("W1_TRAIN_COLLECT_DONE", flush=True)


if __name__ == "__main__":
    main()

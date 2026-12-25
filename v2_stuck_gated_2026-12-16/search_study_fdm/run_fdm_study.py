#!/usr/bin/env python3
"""Stage 1b 训练段分叉仿真：FDM OU 探索三变体在相同 193 个训练快照上测试（零 dev/sealed）。"""
import hashlib
import json
import math
import os
import sys
import time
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
from fdm_core import FDMExploration, FDM_VARIANTS

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
NUT_ADR = 9
OFFSET_DX = 0.01
K = 20
MAX_CHUNKS = 100
ACT = 4
DT = 0.05
SALT = "v2_dev_eval_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def run_fdm_branch(env, e, sim, rob, fx, base_policy, snap, initial_z, ps, ep_seed, tag):
    params = FDM_VARIANTS[tag]
    obs = restore_stuck_snapshot(e, sim, rob, None, snap)
    flt = NormalAdmittance(f_th=15.0)
    flt.reset()
    gen_w = torch.Generator(device="cpu").manual_seed(
        EpisodeRNGSync.derive_seed(ps, ep_seed, f"v2_fdm_stage1b:{tag}"))
    pol = FDMExploration(gen_w, params["rho"], params["k_stale"], params["force_guard"])

    w_np = None
    last_z, last_f = None, None
    w_norms = []
    succeeded = False
    first_b = None
    b_fti, b_ms = 0.0, 0.0
    n_b = 0

    for bci in range(MAX_CHUNKS - K):
        w_np = pol.next_w(initial_z, last_z, last_f)
        w_norms.append(float(np.linalg.norm(w_np)))
        w_in = torch.as_tensor(w_np.reshape(1, ACT, 7), dtype=torch.float32, device="cuda")
        obs_b = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :], dtype=torch.float32, device="cuda")
        a_chunk = np.asarray(base_policy(obs_b, w_in, return_numpy=True)[0])
        f_sum = 0.0
        for si in range(ACT):
            a_use, _ = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fx.read())
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            f_sum += oe_step
            b_fti += oe_step * DT
            b_ms = max(b_ms, float(fr_post["oe_ms"]))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_b is None:
                first_b = bci
        last_z = float(sim.data.site_xpos[rob.eef_site_id][2])
        last_f = f_sum / ACT
        n_b = bci + 1
        if succeeded:
            break

    return dict(outcome="success" if succeeded else "fail", success=bool(succeeded),
                first_succ_branch_chunk=first_b, n_search_chunks=n_b,
                oe_fti_branch=round(b_fti, 4), oe_ms_peak_branch=round(b_ms, 4),
                w_norm_mean=round(float(np.mean(w_norms)), 4),
                n_resets=pol.n_resets, n_ou_steps=pol.n_ou_steps)


def main():
    smoke = "--smoke" in sys.argv
    train_rows = {r["ep_seed"]: r for r in map(json.loads, open(
        "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1/train_episodes.jsonl"))}
    b1 = [json.loads(l) for l in open("/data/coding/dsrl/v2_stuck_gated_2026-12-16/search_study_v1/search_study_branches.jsonl")]
    b1 = sorted([r for r in b1 if r["hold"] == 1], key=lambda r: r["ep_seed"])
    seeds = [int(r["ep_seed"]) for r in b1]
    assert len(seeds) == 193 and all(760000 <= s <= 760999 for s in seeds)
    b1map = {r["ep_seed"]: r for r in b1}
    if smoke:
        b1 = [r for r in b1 if r["label_hard"]][:2]
        b1map = {int(r["ep_seed"]): r for r in b1}

    out_path = os.path.join(HERE, "fdm_branches.jsonl")
    meta_path = os.path.join(HERE, "fdm_run_meta.json")
    script_hash = sha256_16(os.path.abspath(__file__))
    done = set()
    if not smoke:
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            if prev["script_sha256_16"] != script_hash or prev["fdm_core_sha256_16"] != sha256_16(os.path.join(HERE, "fdm_core.py")):
                raise SystemExit("Refuse append: code hash changed")
        else:
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), script_sha256_16=script_hash,
                               fdm_core_sha256_16=sha256_16(os.path.join(HERE, "fdm_core.py")),
                               variants=FDM_VARIANTS, K=K, max_branch_chunks=MAX_CHUNKS - K,
                               training_segment_only="760000-760499"), f, indent=2)
        if os.path.exists(out_path):
            for l in open(out_path):
                try:
                    d = json.loads(l)
                    done.add((d["ep_seed"], d["tag"]))
                except Exception:
                    pass

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    lowdim = env.env
    env_rs = lowdim.env
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)
    base_policy = load_base_policy(cfg)
    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda",
                            custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}

    def current_obs():
        raw = env_rs.get_observation()
        return lowdim.get_observation(raw)["state"].flatten()

    fout = None if smoke else open(out_path, "a")
    t_start = time.time()
    max_z_diff = 0.0
    targets = [int(r["ep_seed"]) for r in b1]

    for si, ep_seed in enumerate(targets):
        ps = int(b1map[ep_seed]["policy_seed"])
        r_tr = train_rows[ep_seed]
        obs, _ = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
        q = sim.data.qpos.copy()
        q[NUT_ADR] += OFFSET_DX
        sim.data.qpos[:] = q
        sim.forward()
        obs = env.step(np.zeros(7))[0]
        pre_fti, pre_ms = 0.0, 0.0
        for ci in range(K):
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = models[ps].predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
            for sj in range(ACT):
                obs, _r, _d, _ = env.step(np.asarray(a_chunk[sj], dtype=np.float64))
                fr_post = fx.read()
                pre_fti += float(fr_post["oe_sum_pegenv"]) * DT
                pre_ms = max(pre_ms, float(fr_post["oe_ms"]))
            z_now = float(sim.data.site_xpos[rob.eef_site_id][2])
            max_z_diff = max(max_z_diff, abs(z_now - float(r_tr["chunks"][ci]["eef_z"])))
        initial_z = z_now
        snap = capture_stuck_snapshot(e, sim, rob, None, dict(ep_seed=ep_seed, K=K), obs_fn=current_obs)

        for tag in FDM_VARIANTS:
            if smoke:
                br1 = run_fdm_branch(env, e, sim, rob, fx, base_policy, snap, initial_z, ps, ep_seed, tag)
                br2 = run_fdm_branch(env, e, sim, rob, fx, base_policy, snap, initial_z, ps, ep_seed, tag)
                assert br1 == br2, f"FDM {tag} not repeatable: {br1} vs {br2}"
                print(f"[SMOKE {ep_seed} {tag}] success={br1['success']} n_b={br1['n_search_chunks']} resets={br1['n_resets']} repeat_ok=True", flush=True)
                continue
            if (ep_seed, tag) in done:
                continue
            t0 = time.time()
            br = run_fdm_branch(env, e, sim, rob, fx, base_policy, snap, initial_z, ps, ep_seed, tag)
            rec = dict(ep_seed=ep_seed, policy_seed=ps, tag=tag, K=K,
                       base_success=bool(r_tr["base_success"]), label_hard=(not bool(r_tr["base_success"])),
                       p_fail_oof=float(b1map[ep_seed]["p_fail_oof"]),
                       outcome=br["outcome"], success=br["success"],
                       n_total_chunks=int(K + br["n_search_chunks"]),
                       first_succ_total_chunk=(int(K + br["first_succ_branch_chunk"]) if br["first_succ_branch_chunk"] is not None else None),
                       oe_fti_total=round(pre_fti + br["oe_fti_branch"], 3),
                       oe_ms_peak_total=round(max(pre_ms, br["oe_ms_peak_branch"]), 3),
                       w_norm_mean=br["w_norm_mean"], n_resets=br["n_resets"], n_ou_steps=br["n_ou_steps"],
                       baseline_oe_fti=float(r_tr["oe_fti"]), baseline_oe_ms_peak=float(r_tr["oe_ms_peak"]),
                       elapsed_s=round(time.time() - t0, 2))
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
        if not smoke and ((si + 1) % 5 == 0 or si < 2):
            print(f"[fdm states {si+1}/{len(targets)}] elapsed={time.time()-t_start:.0f}s max_pre_z_diff={max_z_diff:.2e}", flush=True)

    if fout is not None:
        fout.close()
    if smoke:
        assert max_z_diff < 1e-9
        print("FDM_SMOKE_PASS", flush=True)
    else:
        assert max_z_diff < 1e-9, f"pre-K replay diff {max_z_diff}"
        print("FDM_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()

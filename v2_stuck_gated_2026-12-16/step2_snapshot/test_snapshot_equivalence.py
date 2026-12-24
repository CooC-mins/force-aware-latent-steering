#!/usr/bin/env python3
"""Step 2 门槛单测：快照恢复逐位等价（v2，2026-12-16）。

执行书 §4.3【必过单测】：任取 5 个触发 stuck 的回合，在不中断继续跑 5 个固定噪声
chunk 得到的 (eef_pos, f_ext_norm) 序列，与 restore_stuck_snapshot 恢复后输入相同
5 个噪声 chunk 得到的序列对比，最大绝对误差必须 < 1e-6。

流程：标称策略（DSRL ps=1 ckpt + adm15，+10mm）在训练段 ep_seed 上滚动，
StuckDetector（eef_z 运行时口径）锁存 → capture → 5 个固定 w（r=2.0 球面）chunk 续跑
记录参考序列 → restore → 同样 5 个 w 重放 → 对比。

用法：python test_snapshot_equivalence.py --n_episodes 5 --seed0 760000
"""
import os, sys, warnings, time, math, json, argparse
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch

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
                              StuckDetector, WrenchExtractor6D,
                              capture_stuck_snapshot, restore_stuck_snapshot)

R = "logs/robomimic-dsrl"
CKPT1 = f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
OUT = "v2_stuck_gated_2026-12-16/step2_snapshot"
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
N_REPLAY = 5
TOL = 1e-6
SALT = "v2_snap_test_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=760000)
    args = ap.parse_args()

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    lowdim = env.env
    e = env
    while hasattr(e, 'env'):
        e = e.env
    env_rs = lowdim.env          # EnvRobosuite（get_observation 走 force_update=True）
    assert env_rs.env is e
    sim = e.sim
    rob = e.robots[0]
    fx = EnvForceExtractor(sim)
    wrench = WrenchExtractor6D(sim, eef_site_id=rob.eef_site_id)
    base_policy = load_base_policy(cfg)
    model = DSRL.load(CKPT1, env=None, device='cuda',
                      custom_objects={"diffusion_policy": base_policy})
    device = next(base_policy.base_policy.parameters()).device
    flt = NormalAdmittance(f_th=15.0)
    det = StuckDetector()

    def current_obs():
        raw = env_rs.get_observation()
        return lowdim.get_observation(raw)["state"].flatten()

    rng_w = np.random.default_rng(20261216)

    def run_nominal_to_stuck(ep_seed):
        """返回 (snap, obs, chunk_idx) 或 None（该 seed 未触发）。"""
        obs, derived = EpisodeRNGSync.seed_all_for_episode(env, 1, ep_seed, SALT)
        q = sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; sim.data.qpos[:] = q; sim.forward()
        obs = env.step(np.zeros(7))[0]
        flt.reset()
        det.reset()
        succeeded = False
        for ci in range(MAX_CHUNKS):
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
            f_sum = 0.0
            for si in range(ACT):
                fr_pre = fx.read()
                a_use, _finfo = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
                obs, _r, _d, info_i = env.step(a_use)
                fr_post = fx.read()
                f_sum += float(fr_post["oe_sum_pegenv"])
                succeeded = succeeded or bool(info_i.get('is_success', False))
            eef_z = float(sim.data.site_xpos[rob.eef_site_id][2])
            if det.update(ci, sim.data.site_xpos[rob.eef_site_id], f_sum / ACT, succeeded=succeeded):
                meta = dict(ep_seed=int(ep_seed), derived_seed=int(derived), salt=SALT,
                            policy_ckpt=CKPT1, offset_dx=OFFSET_DX, chunk_idx=ci,
                            latch_tier=det.latch_tier, eef_z=eef_z,
                            wrench6d=[float(x) for x in wrench.get_wrench_world()])
                snap = capture_stuck_snapshot(e, sim, rob, flt, meta, obs_fn=current_obs)
                return snap, np.asarray(snap["obs"]), ci
        return None

    def replay(w_list, obs):
        """输入固定 w 序列，记录逐步 (eef_pos, f_ctl_norm)。"""
        eef_seq, f_seq = [], []
        for w in w_list:
            obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
            w_t = torch.as_tensor(w.reshape(1, ACT, 7), dtype=torch.float32, device=device)
            with torch.no_grad():
                act = base_policy(obs_t, w_t, return_numpy=True)
            a_chunk = np.asarray(act[0]).reshape(ACT, -1)
            for si in range(ACT):
                fr_pre = fx.read()
                a_use, _finfo = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
                obs, _r, _d, _i = env.step(a_use)
                fr_post = fx.read()
                eef_seq.append(sim.data.site_xpos[rob.eef_site_id].copy())
                f_seq.append(float(fr_post["f_ctl_norm"]))
        return np.asarray(eef_seq), np.asarray(f_seq), obs

    results = []
    n_done = 0
    ep_seed = args.seed0
    while n_done < args.n_episodes and ep_seed < args.seed0 + 60:
        t0 = time.time()
        got = run_nominal_to_stuck(ep_seed)
        if got is None:
            print(f"[seed {ep_seed}] 未触发 stuck，跳过 ({time.time()-t0:.1f}s)", flush=True)
            ep_seed += 1
            continue
        snap, obs, ci = got
        w_list = []
        for _ in range(N_REPLAY):
            z = rng_w.normal(0.0, 1.0, size=ACT * 7)
            u = z / np.linalg.norm(z)
            w_list.append(2.0 * u)
        eef_ref, f_ref, _ = replay(w_list, obs)
        obs2 = restore_stuck_snapshot(e, sim, rob, flt, snap)
        assert obs2 is not None, "快照未存 obs"
        eef_out, f_out, _ = replay(w_list, np.asarray(obs2))
        err_eef = float(np.max(np.abs(eef_out - eef_ref)))
        err_f = float(np.max(np.abs(f_out - f_ref)))
        ok = (err_eef < TOL) and (err_f < TOL)
        print(f"[seed {ep_seed}] latch@{ci}({snap['meta']['latch_tier']}) "
              f"err_eef={err_eef:.3e} err_f={err_f:.3e} -> {'PASS' if ok else 'FAIL'} ({time.time()-t0:.1f}s)",
              flush=True)
        results.append(dict(ep_seed=int(ep_seed), latch_chunk=int(ci),
                            latch_tier=snap["meta"]["latch_tier"],
                            err_eef=err_eef, err_f=err_f, passed=bool(ok)))
        n_done += 1
        ep_seed += 1

    verdict = all(r["passed"] for r in results) and len(results) == args.n_episodes
    out = dict(test="snapshot_restore_bit_equivalence", tol=TOL, n_replay_chunks=N_REPLAY,
               n_episodes=len(results), verdict="PASS" if verdict else "FAIL", results=results)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "equivalence_test_results.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nVERDICT: {out['verdict']}  ({len(results)}/{args.n_episodes} episodes)")
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()

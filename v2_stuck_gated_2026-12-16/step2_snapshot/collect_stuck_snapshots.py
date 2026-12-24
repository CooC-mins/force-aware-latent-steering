#!/usr/bin/env python3
"""Step 2 交付：卡阻快照题库采集（v2，2026-12-16）。

执行书 §2.2/§4.3：标称 adm15（+10mm）在训练种子段滚动，每当 StuckDetector 首次锁存，
抓取 MuJoCo 完整快照（含 4×10D 接触探测记忆历史）存入 stuck_snapshots.pkl。
目标 ≥250 个真实卡阻快照。

协议（与 Phase-0/M1c 完全一致）：
  EpisodeRNGSync(env, ps, ep_seed, salt) → qpos[9]+=0.01 → env.step(zeros(7)) →
  DSRL(ps ckpt).predict_diffused 逐 chunk → 逐步 NormalAdmittance@15N + bulk 力读取。
  提前终止：锁存（采快照）/ 成功 / 100 chunk 上限。
  内存记忆 10D/chunk（执行书 §2.1）：[F̄/25N(3), τ̄/1.5N·m(3), Δp_eef/0.02m(3), c_act(1)]，
  hist_buffer 保留最近 4 个 chunk（锁存时随快照落盘）。

用法：
  python collect_stuck_snapshots.py --lane 0 --n_lanes 4 --seed0 760000 --seed1 760999 --target 65
多 lane 按 ep_seed 分片（seed ≡ lane mod n_lanes），互不重叠；汇总用 merge_snapshots.py。
"""
import os, sys, warnings, time, math, json, pickle, argparse
from collections import deque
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
                              StuckDetector, WrenchExtractor6D, capture_stuck_snapshot)

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
OUT = "v2_stuck_gated_2026-12-16/step2_snapshot"
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
SALT = "v2_snap_collect_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]


def atomic_dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--n_lanes", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=760000)
    ap.add_argument("--seed1", type=int, default=760999)
    ap.add_argument("--target", type=int, default=260)
    args = ap.parse_args()

    my_seeds = [s for s in range(args.seed0, args.seed1 + 1) if (s - args.seed0) % args.n_lanes == args.lane]
    snap_path = os.path.join(OUT, f"stuck_snapshots_lane{args.lane}.pkl")
    log_path = os.path.join(OUT, f"collect_log_lane{args.lane}.jsonl")
    os.makedirs(OUT, exist_ok=True)

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    lowdim = env.env
    env_rs = lowdim.env            # EnvRobosuite（get_observation 走 force_update=True）
    e = env
    while hasattr(e, 'env'):
        e = e.env
    assert env_rs.env is e
    sim = e.sim
    rob = e.robots[0]
    fx = EnvForceExtractor(sim)
    wrench = WrenchExtractor6D(sim, eef_site_id=rob.eef_site_id)
    base_policy = load_base_policy(cfg)
    models = {ps: DSRL.load(CKPTS[ps], env=None, device='cuda',
                            custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}
    flt = NormalAdmittance(f_th=15.0)
    det = StuckDetector()

    def current_obs():
        raw = env_rs.get_observation()
        return lowdim.get_observation(raw)["state"].flatten()

    snaps = []
    if os.path.exists(snap_path):
        with open(snap_path, "rb") as f:
            snaps = pickle.load(f)
    done_seeds = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    done_seeds.add(json.loads(line)["ep_seed"])
                except Exception:
                    pass
    print(f"[lane {args.lane}] resume: {len(snaps)} snaps, {len(done_seeds)} seeds done, "
          f"target {args.target}", flush=True)

    fout = open(log_path, "a")
    n_target = args.target
    for i, ep_seed in enumerate(my_seeds):
        if len(snaps) >= n_target:
            break
        if ep_seed in done_seeds:
            continue
        ps = POLICY_SEEDS[i % len(POLICY_SEEDS)]
        model = models[ps]
        t0 = time.time()
        obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
        q = sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; sim.data.qpos[:] = q; sim.forward()
        obs = env.step(np.zeros(7))[0]
        flt.reset()
        det.reset()
        hist = deque(maxlen=4)
        succeeded = False
        outcome = "timeout"
        latch_info = None
        ci_run = 0
        for ci in range(MAX_CHUNKS):
            ci_run = ci
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
            f_sum = 0.0
            w_sum = np.zeros(6, dtype=np.float64)
            n_iv = 0
            p_start = sim.data.site_xpos[rob.eef_site_id].copy()
            for si in range(ACT):
                fr_pre = fx.read()
                a_use, finfo = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
                obs, _r, _d, info_i = env.step(a_use)
                fr_post = fx.read()
                f_sum += float(fr_post["oe_sum_pegenv"])
                w_sum += wrench.get_wrench_world()
                n_iv += int(bool(finfo.get("intervened", False)))
                succeeded = succeeded or bool(info_i.get('is_success', False))
            p_end = sim.data.site_xpos[rob.eef_site_id].copy()
            w_mean = w_sum / ACT
            mem = np.concatenate([
                w_mean[:3] / 25.0,
                w_mean[3:6] / 1.5,
                (p_end - p_start) / 0.02,
                [n_iv / ACT],
            ])
            hist.append(mem)
            eef_z = float(p_end[2])
            if det.update(ci, p_end, f_sum / ACT, succeeded=succeeded):
                meta = dict(ep_seed=int(ep_seed), policy_seed=ps, derived_seed=int(derived),
                            salt=SALT, offset_dx=OFFSET_DX, chunk_idx=ci,
                            latch_tier=det.latch_tier, latch_z=det.latch_z, eef_z=eef_z,
                            succeeded_before_latch=bool(succeeded),
                            hist_buffer=[h.tolist() for h in hist],
                            wrench6d_latch=[float(x) for x in w_mean])
                snap = capture_stuck_snapshot(e, sim, rob, flt, meta, obs_fn=current_obs)
                snaps.append(snap)
                atomic_dump(snaps, snap_path)
                outcome = "snapshot"
                latch_info = f"{det.latch_tier}@{ci}"
                break
            if succeeded:
                outcome = "success"
                break
        rec = dict(ep_seed=int(ep_seed), policy_seed=ps, outcome=outcome,
                   latch=latch_info, chunks_run=ci_run + 1, n_snaps=len(snaps),
                   elapsed_s=round(time.time() - t0, 1))
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        if outcome == "snapshot":
            print(f"[lane {args.lane}] snap {len(snaps)}/{n_target} seed={ep_seed} "
                  f"ps={ps} {latch_info} ({rec['elapsed_s']}s)", flush=True)
    fout.close()
    print(f"[lane {args.lane}] DONE: {len(snaps)} snapshots -> {snap_path}", flush=True)


if __name__ == "__main__":
    main()

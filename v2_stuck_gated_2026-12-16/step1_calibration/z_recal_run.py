#!/usr/bin/env python3
"""z 口径复核：标称局特征日志采集（v2，2026-12-18）——Step 3 前置（DeepSeek 阻断级④）。

动机：Step 1 离线标定用 disp 代理（归档日志无 eef_z），FPR_strict=8.3% 距 10% 门仅 1.7pp
裕度；运行时 A 档是 z 口径（dz_stall_max=0.0015m）。本脚本在训练段跑标称 adm15
（+10mm，与题库采集同协议同 salt 同 ps 轮转），**不干预、不锁存**，逐 chunk 记录
eef_pos/eef_z/平均接触力/成功标志，并让运行时 StuckDetector 旁观记录「若启用会在
哪 chunk 锁存」。离线分析（analyze_z_recal.py）在同一批局上对比 disp/z 两口径的
FPR（成功局首次成功前被锁存）与 Recall（失败局被锁存）。

用法：python z_recal_run.py --seed0 760000 --n 200
断点续跑：读已有 jsonl 的 ep_seed 去重。原子写。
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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance, StuckDetector

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
OUT = "v2_stuck_gated_2026-12-16/step1_calibration"
LOG = os.path.join(OUT, "z_recal_episodes.jsonl")
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
SALT = "v2_snap_collect_v1"          # 与题库采集同协议
POLICY_SEEDS = [1, 2, 3, 4, 5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=760000)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    rob = e.robots[0]
    fx = EnvForceExtractor(sim)
    base_policy = load_base_policy(cfg)
    models = {ps: DSRL.load(CKPTS[ps], env=None, device='cuda',
                            custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}
    flt = NormalAdmittance(f_th=15.0)

    done = set()
    if os.path.exists(LOG):
        with open(LOG) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["ep_seed"])
                except Exception:
                    pass
    print(f"resume: {len(done)} eps done", flush=True)

    fout = open(LOG, "a")
    for i, ep_seed in enumerate(range(args.seed0, args.seed0 + args.n)):
        if ep_seed in done:
            continue
        ps = POLICY_SEEDS[(ep_seed - args.seed0) % len(POLICY_SEEDS)]  # DeepSeek Q1.6：与续跑无关
        model = models[ps]
        t0 = time.time()
        obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
        q = sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; sim.data.qpos[:] = q; sim.forward()
        obs = env.step(np.zeros(7))[0]
        flt.reset()
        det = StuckDetector()          # 旁观：只记录，不干预
        chunks = []
        succeeded = False
        first_succ_chunk = None
        latch_chunk, latch_tier = None, None
        for ci in range(MAX_CHUNKS):
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
            f_sum = 0.0
            p_start = sim.data.site_xpos[rob.eef_site_id].copy()
            for si in range(ACT):
                fr_pre = fx.read()
                a_use, _finfo = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
                obs, _r, _d, info_i = env.step(a_use)
                fr_post = fx.read()
                f_sum += float(fr_post["oe_sum_pegenv"])
                succeeded = succeeded or bool(info_i.get('is_success', False))
                if succeeded and first_succ_chunk is None:
                    first_succ_chunk = ci
            p_end = sim.data.site_xpos[rob.eef_site_id].copy()
            eef_z = float(p_end[2])
            disp_step = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0  # mm/step
            f_mean = f_sum / ACT
            if latch_chunk is None and det.update(ci, p_end, f_mean, succeeded=succeeded):
                latch_chunk, latch_tier = ci, det.latch_tier
            chunks.append([ci, round(eef_z, 6), round(disp_step, 4), round(f_mean, 4),
                           bool(succeeded)])
            if succeeded:
                break
        rec = dict(ep_seed=int(ep_seed), policy_seed=ps,
                   outcome="success" if succeeded else "fail",
                   first_succ_chunk=first_succ_chunk, n_chunks=len(chunks),
                   latch_chunk=latch_chunk, latch_tier=latch_tier, chunks=chunks,
                   elapsed_s=round(time.time() - t0, 1))
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        print(f"[{ep_seed}] ps={ps} {rec['outcome']} chunks={len(chunks)} "
              f"latch={latch_tier}@{latch_chunk} ({rec['elapsed_s']}s)", flush=True)
    fout.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

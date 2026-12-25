#!/usr/bin/env python3
"""P0 消融对照（纯训练段，Gemini 审稿建议）：从相同 K=20 快照执行 w=0 确定性 + adm15 导纳。

与 run_search_study.py 完全相同的 pre-K baseline 重放与快照协议，分支处固定 w=zeros(28)，
从而将“开启 NormalAdmittance(f_th=15)”的顺应收益与“随机 w 探索”收益分离。不触碰 dev/sealed。
"""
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
OUT = os.path.join(HERE, "w0_adm15_branches.jsonl")


def main():
    train_rows = {r["ep_seed"]: r for r in map(json.loads, open(
        "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1/train_episodes.jsonl"))}
    b1 = [json.loads(l) for l in open(os.path.join(HERE, "search_study_branches.jsonl"))]
    b1 = [r for r in b1 if r["hold"] == 1]
    seeds = sorted(r["ep_seed"] for r in b1)
    b1map = {r["ep_seed"]: r for r in b1}
    assert len(seeds) == 193

    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try:
                done.add(json.loads(l)["ep_seed"])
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

    t_start = time.time()
    fout = open(OUT, "a")
    n = 0
    for ep_seed in seeds:
        if ep_seed in done:
            continue
        ps = int(b1map[ep_seed]["policy_seed"])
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
            for si in range(ACT):
                obs, _r, _d, _ = env.step(np.asarray(a_chunk[si], dtype=np.float64))
                fr_post = fx.read()
                pre_fti += float(fr_post["oe_sum_pegenv"]) * DT
                pre_ms = max(pre_ms, float(fr_post["oe_ms"]))
        snap = capture_stuck_snapshot(e, sim, rob, None, dict(ep_seed=ep_seed, K=K), obs_fn=current_obs)

        obs = restore_stuck_snapshot(e, sim, rob, None, snap)
        flt = NormalAdmittance(f_th=15.0)
        flt.reset()
        w_in = torch.zeros(1, ACT, 7, dtype=torch.float32, device="cuda")
        succeeded = False
        first_b = None
        b_fti, b_ms = 0.0, 0.0
        n_search = 0
        for bci in range(MAX_CHUNKS - K):
            obs_b = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :], dtype=torch.float32, device="cuda")
            a_chunk = np.asarray(base_policy(obs_b, w_in, return_numpy=True)[0])
            for si in range(ACT):
                a_use, _ = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fx.read())
                obs, _r, _d, info_i = env.step(a_use)
                fr_post = fx.read()
                oe_step = float(fr_post["oe_sum_pegenv"])
                b_fti += oe_step * DT
                b_ms = max(b_ms, float(fr_post["oe_ms"]))
                succeeded = succeeded or bool(info_i.get("is_success", False))
                if succeeded and first_b is None:
                    first_b = bci
            n_search = bci + 1
            if succeeded:
                break
        rec = dict(ep_seed=ep_seed, policy_seed=ps, base_success=bool(train_rows[ep_seed]["base_success"]),
                   outcome="success" if succeeded else "fail", success=bool(succeeded),
                   n_total_chunks=int(K + n_search),
                   first_succ_total_chunk=int(K + first_b) if first_b is not None else None,
                   oe_fti_total=round(pre_fti + b_fti, 3),
                   oe_ms_peak_total=round(max(pre_ms, b_ms), 3),
                   p_fail_oof=b1map[ep_seed]["p_fail_oof"],
                   elapsed_s=round(time.time() - t_start, 1))
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        n += 1
        if n % 20 == 0:
            print(f"[w0 control {n}/{len(seeds)-len(done)}] elapsed_total={time.time()-t_start:.0f}s", flush=True)
    fout.close()
    print("W0_CONTROL_DONE", flush=True)


if __name__ == "__main__":
    main()

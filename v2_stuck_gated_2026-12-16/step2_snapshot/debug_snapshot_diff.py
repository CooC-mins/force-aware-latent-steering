#!/usr/bin/env python3
"""调试：快照恢复后逐步对比 a_use / obs / qpos / qvel，定位逐位分叉源头。"""
import os, sys, warnings, time, math, json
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
                              StuckDetector, capture_stuck_snapshot, restore_stuck_snapshot)

R = "logs/robomimic-dsrl"
CKPT1 = f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
NUT_ADR = 9
OFFSET_DX = 0.01
ACT = 4
SEED = int(os.environ.get("DBG_SEED", "760009"))
SALT = "v2_snap_test_v1"

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
lowdim = env.env
e = env
while hasattr(e, 'env'):
    e = e.env
env_rs = lowdim.env
sim = e.sim
rob = e.robots[0]
fx = EnvForceExtractor(sim)
base_policy = load_base_policy(cfg)
model = DSRL.load(CKPT1, env=None, device='cuda', custom_objects={"diffusion_policy": base_policy})
device = next(base_policy.base_policy.parameters()).device
flt = NormalAdmittance(f_th=15.0)
det = StuckDetector()


def current_obs():
    raw = env_rs.get_observation()
    return lowdim.get_observation(raw)["state"].flatten()


# --- 标称阶段到 stuck ---
obs, derived = EpisodeRNGSync.seed_all_for_episode(env, 1, SEED, SALT)
q = sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
flt.reset(); det.reset()
succeeded = False
snap = None
for ci in range(100):
    obs_b = obs[None, :]
    with torch.no_grad():
        act, _ = model.predict_diffused(obs_b, deterministic=False)
    a_chunk = act[0].reshape(ACT, -1)
    f_sum = 0.0
    for si in range(ACT):
        fr_pre = fx.read()
        a_use, _ = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
        obs, _r, _d, info_i = env.step(a_use)
        fr_post = fx.read()
        f_sum += float(fr_post["oe_sum_pegenv"])
        succeeded = succeeded or bool(info_i.get('is_success', False))
    eef_z = float(sim.data.site_xpos[rob.eef_site_id][2])
    if det.update(ci, sim.data.site_xpos[rob.eef_site_id], f_sum / ACT, succeeded=succeeded):
        snap = capture_stuck_snapshot(e, sim, rob, flt, dict(chunk_idx=ci), obs_fn=current_obs)
        obs = np.asarray(snap["obs"])   # 对称协议：REF 续跑也用 forward 后的 obs
        print(f"latched @ chunk {ci}")
        break
assert snap is not None

obs_at_snap = obs.copy()
qpos_at_snap = sim.data.qpos.copy()
site_at_snap = sim.data.site_xpos[rob.eef_site_id].copy()

# --- 固定 w ---
rng = np.random.default_rng(20261216)
w_list = []
for _ in range(5):
    z = rng.normal(0.0, 1.0, size=ACT * 7)
    w_list.append(2.0 * z / np.linalg.norm(z))

def replay1(w, obs, tag):
    obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
    w_t = torch.as_tensor(w.reshape(1, ACT, 7), dtype=torch.float32, device=device)
    with torch.no_grad():
        act = base_policy(obs_t, w_t, return_numpy=True)
    a_chunk = np.asarray(act[0]).reshape(ACT, -1)
    print(f"[{tag}] DP out a_chunk[0][:4] = {a_chunk[0][:4]}")
    recs = []
    for si in range(ACT):
        fr_pre = fx.read()
        a_use, _f = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
        obs, _r, _d, _i = env.step(a_use)
        fr_post = fx.read()
        recs.append(dict(a_use=a_use.copy(),
                         qpos=sim.data.qpos.copy(),
                         qvel=sim.data.qvel.copy(),
                         site=sim.data.site_xpos[rob.eef_site_id].copy(),
                         f=float(fr_post["f_ctl_norm"]),
                         obs=obs.copy()))
    return recs, obs

print("=== REF replay 5 chunks ===")
ref_recs = []
obs_cur = np.asarray(snap["obs"])
for k, w in enumerate(w_list):
    recs, obs_cur = replay1(w, obs_cur, f"REF-c{k}")
    ref_recs.append(recs)
# --- DP 确定性自检：同输入连调两次，输出必须逐位一致 ---
obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
w_t = torch.as_tensor(w_list[0].reshape(1, ACT, 7), dtype=torch.float32, device=device)
with torch.no_grad():
    a1 = base_policy(obs_t, w_t, return_numpy=True)
    a2 = base_policy(obs_t, w_t, return_numpy=True)
print("DP 确定性自检 max|a1-a2| =", float(np.max(np.abs(a1 - a2))))

# --- restore & replay ---
restore_stuck_snapshot(e, sim, rob, flt, snap)
obs2 = np.asarray(snap["obs"])
print("=== RESTORED replay 5 chunks ===")
out_recs = []
obs_cur2 = obs2
for k, w in enumerate(w_list):
    recs, obs_cur2 = replay1(w, obs_cur2, f"RST-c{k}")
    out_recs.append(recs)

for k in range(len(w_list)):
    for si in range(ACT):
        d_a = np.max(np.abs(out_recs[k][si]["a_use"] - ref_recs[k][si]["a_use"]))
        d_q = np.max(np.abs(out_recs[k][si]["qpos"] - ref_recs[k][si]["qpos"]))
        d_s = np.max(np.abs(out_recs[k][si]["site"] - ref_recs[k][si]["site"]))
        d_f = abs(out_recs[k][si]["f"] - ref_recs[k][si]["f"])
        d_o = np.max(np.abs(out_recs[k][si]["obs"] - ref_recs[k][si]["obs"]))
        print(f"chunk{k} step{si}: d_a={d_a:.2e} d_qpos={d_q:.2e} d_site={d_s:.2e} d_f={d_f:.2e} d_obs={d_o:.2e}")

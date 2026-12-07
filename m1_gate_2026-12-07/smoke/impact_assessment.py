#!/usr/bin/env python3
"""影响评估：真实 policy rollout 中的 obj×peg 接触，struct 访问器（旧生产路径）vs bulk 访问器（正确值）。"""
import os, sys, warnings, time, math, json
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import mujoco

from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
import torch
from utils import load_base_policy
from stable_baselines3.dsrl.dsrl import DSRL

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
e = env
while hasattr(e, 'env'):
    e = e.env
sim = e.sim
raw_model, raw_data = sim.model._model, sim.data._data
geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]

def kind(gname):
    if gname is None: return 'peg'
    if gname.startswith('gripper0'): return 'gripper'
    if gname.startswith('SquareNut'): return 'obj'
    if gname.startswith('RoundNut'): return 'roundnut'
    if gname in ('table_collision', 'floor') or (gname and gname.startswith('mount0')): return 'env'
    if gname.startswith('robot0'): return 'robot'
    return 'othergeom'

base_policy = load_base_policy(cfg)
ckpt = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
model = DSRL.load(ckpt, env=None, device='cuda', custom_objects={"diffusion_policy": base_policy})

records = []
obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
obs_b = np.expand_dims(obs, 0)

MAX_CHUNKS = 100
ACT = 4
for chunk in range(MAX_CHUNKS):
    with torch.no_grad():
        act, _ = model.predict_diffused(obs_b, deterministic=False)
    a = act[0] if act.ndim == 2 else act
    a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
    for si in range(ACT):
        ret = env.step(np.asarray(a_chunk[si], dtype=np.float64))
        obs = ret[0]; obs_b = np.expand_dims(obs, 0)
        frames_bulk = np.asarray(raw_data.contact.frame)   # correct bulk accessor
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            res = np.zeros(6)
            mujoco.mj_contactForce(raw_model, raw_data, i, res)
            loc = res[:3].copy()
            fw_struct = c.frame.reshape(3, 3).T @ loc     # OLD production path
            fw_bulk = frames_bulk[i].reshape(3, 3).T @ loc  # correct path
            k1, k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
            records.append({
                "pair": f"{geom_names[c.geom1]}x{geom_names[c.geom2]}",
                "kinds": f"{k1}x{k2}", "chunk": chunk,
                "loc_norm": float(np.linalg.norm(loc)),
                "fn_struct": float(np.linalg.norm(fw_struct)),
                "fn_bulk": float(np.linalg.norm(fw_bulk)),
                "struct_frame_zero": bool(np.abs(np.asarray(c.frame)).max() < 1e-12),
            })

with open("m1_gate_2026-12-07/smoke/impact_records.json", "w") as f:
    json.dump(records, f)

oe = [r for r in records if set(r['kinds'].split('x')) == {'obj', 'peg'} and r['loc_norm'] > 1e-9]
oenv = [r for r in records if set(r['kinds'].split('x')) == {'obj', 'env'} and r['loc_norm'] > 1e-9]
print(f"total contacts: {len(records)}; obj×peg nonzero: {len(oe)}; obj×env nonzero: {len(oenv)}")
def summ(name, rows):
    if not rows:
        print(f"[{name}] none"); return
    ls = np.array([r['loc_norm'] for r in rows])
    ss = np.array([r['fn_struct'] for r in rows])
    bs = np.array([r['fn_bulk'] for r in rows])
    zc = sum(r['struct_frame_zero'] for r in rows)
    print(f"[{name}] n={len(rows)} struct_frame_zero={zc}")
    print(f"  loc_norm   mean={ls.mean():.4f}")
    print(f"  fn_struct  mean={ss.mean():.4f}  ratio struct/loc={ss.mean()/ls.mean():.4f}")
    print(f"  fn_bulk    mean={bs.mean():.4f}  ratio bulk/loc={bs.mean()/ls.mean():.6f}")
    print(f"  per-contact struct/bulk ratio: median={np.median(ss/np.maximum(bs,1e-12)):.4f} min={np.min(ss/np.maximum(bs,1e-12)):.4f} max={np.max(ss/np.maximum(bs,1e-12)):.4f}")
summ("obj×peg", oe)
summ("obj×env", oenv)
print("success flag:", bool(getattr(env, '_check_success', lambda: None)() if hasattr(env, '_check_success') else False))
print("done")

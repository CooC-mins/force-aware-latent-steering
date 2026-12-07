#!/usr/bin/env python3
"""Scratch probe #6 (decisive): settle then press -z; print nut geom sizes and real contact forces."""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np, math, time
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
import mujoco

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
    if gname in ('table_collision','floor') or gname.startswith('mount0'): return 'env'
    if gname.startswith('robot0'): return 'robot'
    return 'othergeom'

# nut geom sizes and world positions (bottom extent)
nut_bid = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, 'SquareNut_main')
print("== nut collision geoms ==")
for g in range(sim.model.ngeom):
    n = geom_names[g]
    if n and n.startswith('SquareNut') and 'visual' not in n:
        print(f"  geom {g} {n} type={raw_model.geom_type[g]} size={raw_model.geom_size[g]} "
              f"bodypos={np.round(raw_model.geom_pos[g],4)}")
obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
# settle
for _ in range(20):
    env.step(np.zeros(7))
def state(tag):
    z = raw_data.xpos[nut_bid]
    rows = []
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
        frame = c.frame.reshape(3,3)
        fw = frame.T @ res[:3]
        k1,k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
        rows.append((geom_names[c.geom1],geom_names[c.geom2],k1,k2,c.dist,fw))
    print(f"[{tag}] nut_z={z[2]:.4f} ncon={len(rows)}")
    for g1,g2,k1,k2,dist,fw in rows:
        if np.linalg.norm(fw) > 0.01 or 'obj' in (k1,k2):
            print(f"    {g1}[{k1}]x{g2}[{k2}] dist={dist:.4f} fw={np.round(fw,3)}")
    return rows
state("settle20")
a = np.zeros(7); a[2] = -1.0
max_oe = 0.0
for s in range(60):
    env.step(a)
    rows = state(f"-z {s}") if s % 10 == 0 else None
    oe = 0.0; net=np.zeros(3); det=[]
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        k1,k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
        if 'obj' in (k1,k2) and (k1 in ('peg','env') or k2 in ('peg','env')):
            res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
            fw = c.frame.reshape(3,3).T @ res[:3]
            oe += np.linalg.norm(fw); det.append((k1,k2,fw.copy()))
            net += fw if k1=='obj' else -fw
    if oe > max_oe:
        max_oe = oe
        print(f"    >> -z step {s}: oe_sum={oe:.3f} net(obj-side)={np.round(net,3)}")
env.close()
print(f"probe6 done, max_oe={max_oe:.3f}")

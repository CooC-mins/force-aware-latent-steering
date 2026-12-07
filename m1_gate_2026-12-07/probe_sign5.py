#!/usr/bin/env python3
"""Scratch probe #5: table/nut/peg geometry + raw contacts + maneuver to press nut onto peg top."""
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

def bid(n): return mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, n)

obs = env.reset(seed=50000)
# table geom
for g in range(sim.model.ngeom):
    if geom_names[g] == 'table_collision':
        print(f"table_collision geom {g}: pos={np.round(raw_data.geom_xpos[g],4)} size={np.round(raw_model.geom_size[g],4)} type={raw_model.geom_type[g]}")
# peg geoms world z range
for g in [13,14,15,16]:
    pos = raw_data.geom_xpos[g]; size = raw_model.geom_size[g]
    print(f"peg geom {g}: pos={np.round(pos,4)} size={np.round(size,4)}")
nut_bid = bid('SquareNut_main')
print("nut qpos:", np.round(raw_data.qpos[9:16],4))
nut_z = raw_data.xpos[nut_bid][2]
print("nut center z:", nut_z)

def all_contacts():
    recs=[]
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        res=np.zeros(6); mujoco.mj_contactForce(raw_model,raw_data,i,res)
        fw = c.frame.reshape(3,3).T @ res[:3]
        recs.append((geom_names[c.geom1], geom_names[c.geom2], kind(geom_names[c.geom1]), kind(geom_names[c.geom2]), fw.copy(), c.frame.reshape(3,3)[0].copy()))
    return recs

# settle -z
a = np.zeros(7); a[2] = -1.0
for s in range(40):
    env.step(a)
print("after settle: nut=", np.round(raw_data.xpos[nut_bid],4))
print("raw contacts (incl tiny):")
for r in all_contacts():
    print("  ", r[0], "x", r[1], f"[{r[2]},{r[3]}]", "fw=", np.round(r[4],3))

# push +x toward peg1 at full speed, keep slight -z; track nut x
a2 = np.zeros(7); a2[0] = 1.0; a2[2] = -0.2
for s in range(60):
    env.step(a2)
    if s % 10 == 0:
        print(f"push step {s}: nut={np.round(raw_data.xpos[nut_bid],4)}")
recs = [r for r in all_contacts() if 'obj' in (r[2],r[3]) and (r[2] in ('peg','env') or r[3] in ('peg','env'))]
print("oe contacts after push:", [(r[0],r[1],np.round(r[4],2).tolist()) for r in recs])
net = np.zeros(3)
for r in recs:
    net += r[4] if r[2]=='obj' else -r[4]
print("net(obj-side):", np.round(net,3))
env.close()
print("probe5 done")

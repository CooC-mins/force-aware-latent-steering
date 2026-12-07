#!/usr/bin/env python3
"""Scratch probe #4: geometry + find a maneuver that yields obj*(peg|env) > 2N with +z force on the nut."""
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

def name2id_body(n): return mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, n)

obs = env.reset(seed=50000)
nut_bid = name2id_body('SquareNut_main')
p1_bid = name2id_body('peg1')
p2_bid = name2id_body('peg2')
print("nut pos @reset:", np.round(raw_data.xpos[nut_bid],4))
print("peg1 pos:", np.round(raw_data.xpos[p1_bid],4))
print("peg2 pos:", np.round(raw_data.xpos[p2_bid],4))
# geom z ranges for pegs and nut
for g in [13,14,15,16]:
    print(f"geom {g} body={raw_model.geom_bodyid[g]} pos={np.round(raw_data.geom_xpos[g],4)}")
# peg geom sizes
for g in [13,14,15,16]:
    print(f"geom {g} size={np.round(raw_model.geom_size[g],4)} type={raw_model.geom_type[g]}")
# nut geom sizes
for g in range(sim.model.ngeom):
    if geom_names[g] and geom_names[g].startswith('SquareNut') and 'visual' not in geom_names[g]:
        print(f"nut geom {g} {geom_names[g]} size={np.round(raw_model.geom_size[g],4)}")
print("eef z @reset:", raw_data.site_xpos[e.robots[0].eef_site_id][2])

def oe_contacts():
    recs = []
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
        frame = c.frame.reshape(3,3)
        fw = frame.T @ res[:3]
        fn = np.linalg.norm(fw)
        if fn < 1e-9: continue
        k1, k2 = kind(geom_names[c.geom1]), kind(geom_names[c.geom2])
        if 'obj' in (k1,k2) and (k1 in ('peg','env') or k2 in ('peg','env')):
            recs.append((geom_names[c.geom1], geom_names[c.geom2], k1, k2, fw.copy(), frame[0].copy()))
    return recs

def net_obj_side(recs):
    net = np.zeros(3)
    for g1,g2,k1,k2,fw,nrm in recs:
        net += fw if k1=='obj' else -fw
    return net

# phase 1: -z to settle (like sign test)
a = np.zeros(7); a[2] = -1.0
for step in range(40):
    env.step(a)
print("after 40 -z steps: nut z=", raw_data.xpos[nut_bid], "oe=", [ (r[0],r[1],np.round(r[4],2)) for r in oe_contacts()])

# phase 2 candidates: push nut toward peg1 (nut offset +x 10mm => peg1 is at -x side? check nut vs peg1 x)
print("nut xy:", np.round(raw_data.xpos[nut_bid][:2],4), "peg1 xy:", np.round(raw_data.xpos[p1_bid][:2],4))
dx = np.sign(raw_data.xpos[p1_bid][0] - raw_data.xpos[nut_bid][0])
print("push direction x sign:", dx)
a2 = np.zeros(7); a2[0] = dx*0.5; a2[2] = -1.0   # push toward peg1 while pressing down
hits = []
for step in range(120):
    env.step(a2)
    recs = oe_contacts()
    net = net_obj_side(recs)
    fn = np.linalg.norm(net)
    tot = sum(np.linalg.norm(r[4]) for r in recs)
    if tot > 1.0:
        hits.append((step, tot, net.copy(), [(r[0],r[1],np.round(r[4],2).tolist()) for r in recs]))
    if step % 20 == 0:
        print(f"p2 step {step}: tot={tot:.3f} net={np.round(net,3)} ncon={len(recs)} nutz={raw_data.xpos[nut_bid][2]:.4f}")
    if tot > 5.0:
        break
print("=== hits (tot>1N) count:", len(hits))
for h in hits[:5] + hits[-3:]:
    print(h[0], f"tot={h[1]:.3f}", "net=", np.round(h[2],3), h[3])
env.close()
print("probe4 done")

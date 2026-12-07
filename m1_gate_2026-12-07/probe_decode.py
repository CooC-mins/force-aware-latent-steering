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
while hasattr(e, 'env'): e = e.env
sim = e.sim
raw_model, raw_data = sim.model._model, sim.data._data
geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]
obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
a = np.zeros(7); a[2] = -1.0
for s in range(30): env.step(a)
print("opt.cone:", raw_model.opt.cone, "(0=pyramidal,1=elliptic)")
for i in range(sim.data.ncon):
    c = sim.data.contact[i]
    res = np.zeros(6); mujoco.mj_contactForce(raw_model, raw_data, i, res)
    addr = c.efc_address
    dim = c.dim
    nrow = 2*(dim-1)
    rows = raw_data.efc_force[addr:addr+nrow]
    fr = np.array(c.friction)
    # manual decode
    N = float(rows.sum())
    tang = [(float(rows[2*k])-float(rows[2*k+1]))*float(fr[k]) for k in range(dim-1)]
    print(f"{geom_names[c.geom1]}x{geom_names[c.geom2]} dim={dim} addr={addr} friction={np.round(fr,3)}")
    print(f"   rows={np.round(rows,4)}  manual=[{N:.4f},{np.round(tang,4)}]  mjc res[:3]={np.round(res[:3],4)}")
env.close()
